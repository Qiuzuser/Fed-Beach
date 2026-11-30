"""MMA++ after native CLIP/Mistral blocks, with shared bottlenecks and scales."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from network.VLM.unified import UnifiedLLaVA, validate_projector, _vision_forward
from network.VLM.unified_adapter import AdapterAfterBlock, effective_visual_blocks
from util.vlm.adapter_protocol import WIDTH, DROPOUT
from util.vlm.protocol import seed_for


@dataclass(frozen=True)
class AdapterContext:
    visual: torch.Tensor
    text: torch.Tensor
    scale: float


class RoutingContext:
    def __init__(self):
        self._value = ContextVar('mmapp_token_routes', default=None)

    @property
    def current(self):
        return self._value.get()

    @contextmanager
    def use(self, state):
        token = self._value.set(state)
        try:
            yield
        finally:
            self._value.reset(token)


class SharedBottleneckAdapter(nn.Module):
    def __init__(self, hidden_size, generator, width=WIDTH):
        super().__init__()
        self.dropout = nn.Dropout(DROPOUT)
        self.activation = nn.Tanh()
        for name, source, target in (
            ('visual_down',hidden_size,width), ('visual_up',width,hidden_size),
            ('text_down',hidden_size,width), ('text_up',width,hidden_size),
            ('shared_projection',width,width),
        ):
            linear = nn.Linear(source,target,bias=False,device='meta',dtype=torch.float32).to_empty(device='cpu')
            nn.init.normal_(linear.weight,mean=0.,std=.02,generator=generator)
            setattr(self,name,linear)

    def branch(self, value, modality):
        down, up = getattr(self,modality+'_down'), getattr(self,modality+'_up')
        value = self.activation(down(self.dropout(value)))
        value = self.activation(self.shared_projection(value))
        return up(value)

    def forward(self, value, state):
        if (state is None or state.visual.shape != value.shape[:-1]
                or state.text.shape != value.shape[:-1]):
            raise ValueError('MMA++ requires token routes matching this decoder invocation')
        result = torch.zeros_like(value)
        for modality, mask in (('visual',state.visual),('text',state.text)):
            if mask.any():
                result[mask] = self.branch(value[mask],modality).to(result.dtype)*state.scale
        return result


class MMAAfterLinear(nn.Module):
    """Historical linear-output layout, kept for reference algebra tests."""
    def __init__(self, linear, generator, routing):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.adapter = SharedBottleneckAdapter(linear.out_features,generator).to(linear.weight.device)
        self.routing = routing

    def forward(self, value):
        output = self.linear(value)
        return output+self.adapter(output.float(),self.routing.current).to(output.dtype)


class MMAAfterBlock(AdapterAfterBlock):
    def __init__(self, block, hidden_size, generator, routing):
        super().__init__(block,SharedBottleneckAdapter(hidden_size,generator))
        self.routing = routing

    def delta(self, hidden):
        return self.adapter(hidden.float(),self.routing.current)


class VisualSharedAdapter(nn.Module):
    def __init__(self, hidden_size, shared_projection, generator):
        super().__init__()
        self.dropout = nn.Dropout(DROPOUT)
        self.activation = nn.Tanh()
        self.shared_projection = shared_projection
        for name,source,target in (('visual_down',hidden_size,WIDTH),('visual_up',WIDTH,hidden_size)):
            linear = nn.Linear(source,target,bias=False,device='meta',dtype=torch.float32).to_empty(device='cpu')
            nn.init.normal_(linear.weight,mean=0.,std=.02,generator=generator)
            setattr(self,name,linear)

    def forward(self, value):
        return self.visual_up(self.activation(self.shared_projection(
            self.activation(self.visual_down(self.dropout(value))))))


class MMAVisualAfterBlock(AdapterAfterBlock):
    def __init__(self, block, adapter, routing):
        super().__init__(block,adapter)
        self.routing = routing

    def delta(self, hidden):
        if self.routing.current is None:
            raise ValueError('MMA++ vision blocks require an explicit residual scale')
        return self.adapter(hidden.float())*float(self.routing.current)


def apply_mmapp_scope(model, method, seed, expected_layers=32, *, routing, vision_routing):
    if method != 'mmapp_vlm':
        raise ValueError('MMA++ requires mmapp_vlm')
    layers = model.model.layers
    validate_projector(model)
    if len(layers)!=expected_layers:
        raise ValueError('Unexpected Mistral decoder layer count')
    hidden, visual = model.config.hidden_size, model.config.mm_hidden_size
    if expected_layers==32 and (hidden,visual)!=(4096,1024):
        raise ValueError('Formal MMA++ architecture requires Mistral-7B and CLIP ViT-L/14')
    for layer in layers:
        if isinstance(layer,AdapterAfterBlock):raise ValueError('MMA++ injection cannot be repeated')
        linear = layer.mlp.down_proj
        if not isinstance(linear,nn.Linear) or linear.out_features!=hidden:
            raise ValueError('MMA++ requires original Mistral FFN down_proj projections')
    reference = sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    generator = torch.Generator(device='cpu').manual_seed(seed_for(seed,'vlm_mmapp_bottleneck_adapter'))
    layout = []
    for index, layer in enumerate(layers):
        layers[index] = MMAAfterBlock(layer,hidden,generator,routing)
        layout.append(dict(target=f'model.layers.{index}',
            placement='after_complete_block_FFN_outer_residual',hidden_size=hidden,
            bottleneck_size=WIDTH,modality_branches=['visual_tokens','text_tokens'],
            shared_projection='per_layer_256x256_shared_between_modalities',
            bias=False,activation='Tanh',dropout=DROPOUT))
    tower = model.get_vision_tower()
    visual_layers,count = effective_visual_blocks(tower)
    if count>len(layers):raise ValueError('MMA++ needs one language bottleneck per effective visual layer')
    if expected_layers==32 and (count!=23 or tower.config.hidden_size!=1024):
        raise ValueError('Formal MMA++ uses the 23 effective CLIP ViT-L/14 blocks')
    visual_generator = torch.Generator().manual_seed(seed_for(seed,'vlm_mmapp_visual_block_adapter'))
    for index in range(count):
        block = visual_layers[index]
        if isinstance(block,AdapterAfterBlock) or not isinstance(block.mlp.fc2,nn.Linear):
            raise ValueError('MMA++ requires original CLIP blocks')
        adapter = VisualSharedAdapter(visual,layers[index].adapter.shared_projection,visual_generator)
        visual_layers[index] = MMAVisualAfterBlock(block,adapter,vision_routing)
        layout.append(dict(kind='shared_visual_adapter',target=f'vision_model.encoder.layers.{index}',
            placement='after_complete_block_FFN_outer_residual',hidden_size=visual,bottleneck_size=WIDTH,
            shared_language_layer=index,bias=False,activation='Tanh',dropout=DROPOUT))
    tower.forward = MethodType(_vision_forward,tower)
    model.model.mm_projector.requires_grad_(True)
    for parameter in model.parameters():
        parameter.data = parameter.data.to(dtype=torch.float32 if parameter.requires_grad else torch.bfloat16)
    return reference,layout


def feature_consistency_sum(visual, text, reference_visual, reference_text):
    """Author Eq.(19): negative cosine, separately reduced over paired QA."""
    if visual.shape!=reference_visual.shape or text.shape!=reference_text.shape:
        raise ValueError('MMA++ feature pairs must have matching shapes')
    with torch.autocast(device_type=visual.device.type,enabled=False):
        # Match the author's normalized encoders followed by CosineSimilarity.
        visual, text = F.normalize(visual.float(),dim=-1), F.normalize(text.float(),dim=-1)
        rv = F.normalize(reference_visual.detach().float(),dim=-1)
        rt = F.normalize(reference_text.detach().float(),dim=-1)
        return (-F.cosine_similarity(visual,rv,dim=-1).sum(),
                -F.cosine_similarity(text,rt,dim=-1).sum())


class MMAPlusPlusLLaVA(UnifiedLLaVA):
    layout_kind = 'adapter_targets'

    def __init__(self,args,native_model=None,tokenizer=None,processor=None):
        routing,vision_routing = RoutingContext(),RoutingContext()
        def scope(model,method,seed,expected_layers=32):
            return apply_mmapp_scope(model,method,seed,expected_layers,routing=routing,vision_routing=vision_routing)
        super().__init__(args,native_model,tokenizer,processor,scope_factory=scope)
        self.routing = routing
        self.vision_routing = vision_routing
        self.train_scale = float(args.mmapp_train_scale)
        self.inference_scale = float(args.mmapp_test_scale)
        self.consistency_weight = float(args.mmapp_weight)
        self.reset_loss_statistics()

    def reset_loss_statistics(self):
        self.pending_auxiliary = None
        self.loss_statistics = dict(answer_ce_sum=0.,answer_tokens=0,visual_consistency_sum=0.,
            text_consistency_sum=0.,consistency_QA=0,student_decoder_calls=0,reference_decoder_calls=0,
            reference_scale_sum=0.,reference_scale_count=0,student_vision_passes=0,reference_vision_passes=0)

    def pop_auxiliary(self):
        value,self.pending_auxiliary = self.pending_auxiliary,None
        return value

    def train_mode(self):
        super().train_mode()
        for module in self.hf_model.modules():
            if isinstance(module,(SharedBottleneckAdapter,VisualSharedAdapter)):module.train()

    def prepare(self,rows,training):
        encoder = self.hf_model.get_vision_tower().vision_tower.vision_model.encoder
        self._bind_module_checkpoint(encoder,self.vision_routing)
        scale = self.vision_routing.current
        if scale is None:scale = self.train_scale if training else self.inference_scale
        with self.vision_routing.use(scale):
            prepared = super().prepare(rows,training)
        for row,meta in zip(rows,prepared[-1]):
            tokens = self.encode(row,training)[0]
            meta['visual_start'] = int(tokens.eq(-200).nonzero(as_tuple=False).item())
            meta['visual_end'] = meta['visual_start']+meta['visual_tokens']
            if meta['visual_end']>meta['prompt_tokens']:
                raise ValueError('MMA++ image span must precede the answer')
        return prepared

    def _prepare_at_scale(self, rows, training, scale, reference=False):
        key = 'reference_vision_passes' if reference else 'student_vision_passes'
        self.loss_statistics[key] += 1
        with self.vision_routing.use(float(scale)):
            return self.prepare(rows,training)

    @staticmethod
    def routes(prepared,scale):
        _,attention,_,_,metadata = prepared
        visual = torch.zeros_like(attention,dtype=torch.bool)
        for i,meta in enumerate(metadata):
            indices = attention[i].bool().nonzero(as_tuple=False).flatten()
            start,end = meta['visual_start'],meta['visual_end']
            if not 0<=start<end<=len(indices):raise ValueError('Invalid native MMA++ image token span')
            visual[i,indices[start:end]] = True
        return AdapterContext(visual,attention.bool() & ~visual,float(scale))

    @staticmethod
    def context_only(prepared):
        embeds,attention,_,_,metadata = prepared
        rows = [row[mask.bool()][:meta['prompt_tokens']].detach()
                for row,mask,meta in zip(embeds,attention,metadata)]
        lengths = torch.tensor([len(row) for row in rows],device=embeds.device)
        packed = nn.utils.rnn.pad_sequence(rows,batch_first=True)
        positions = torch.arange(packed.shape[1],device=embeds.device)[None].expand(len(rows),-1)
        mask = positions<lengths[:,None]
        return packed,mask,positions,None,metadata

    @staticmethod
    def read_features(hidden,prepared,state):
        _,attention,_,_,metadata = prepared
        indices = torch.stack([mask.bool().nonzero(as_tuple=False)[meta['prompt_tokens']-1,0]
                               for mask,meta in zip(attention,metadata)])
        text = hidden[torch.arange(len(indices),device=hidden.device),indices]
        with torch.autocast(device_type=hidden.device.type,enabled=False):
            visual = torch.stack([row[mask].float().mean(0) for row,mask in zip(hidden,state.visual)])
        return visual,text

    def _bind_checkpoint_context(self):
        self._bind_module_checkpoint(self.hf_model.model,self.routing)

    @staticmethod
    def _bind_module_checkpoint(module,routing):
        original = getattr(module,'_gradient_checkpointing_func',None)
        if original is None or getattr(original,'_mmapp_routing',None) is routing:return
        def bound_checkpoint(function,*args,**kwargs):
            state = routing.current
            def bound_forward(*inputs,**options):
                with routing.use(state):return function(*inputs,**options)
            return original(bound_forward,*args,**kwargs)
        bound_checkpoint._mmapp_routing = routing
        module._gradient_checkpointing_func = bound_checkpoint

    def _decoder(self,prepared,scale,reference=False):
        self._bind_checkpoint_context()
        embeds,attention,positions,_,_ = prepared
        state = self.routes(prepared,scale)
        key = 'reference_decoder_calls' if reference else 'student_decoder_calls'
        self.loss_statistics[key] += 1
        with self.routing.use(state):
            hidden = self.hf_model.model(inputs_embeds=embeds,attention_mask=attention,
                position_ids=positions,use_cache=False,return_dict=True).last_hidden_state
        return hidden,state

    def _answer_ce(self,hidden,prepared):
        _,mask,_,labels,_ = prepared
        valid = labels[:,1:].ne(-100) & mask[:,1:].bool()
        targets = labels[:,1:][valid]
        if not targets.numel():raise ValueError('MMA++ requires answer/EOS supervision')
        states = hidden[:,:-1][valid]
        def ce_chunk(features,targets):
            with self.autocast():logits = self.hf_model.lm_head(features)
            with torch.autocast(device_type=self.device.type,enabled=False):
                return F.cross_entropy(logits.float(),targets,reduction='sum')
        loss = states.new_zeros((),dtype=torch.float32)
        size = self.args.mmapp_loss_chunk_tokens
        for start in range(0,len(targets),size):
            loss = loss+checkpoint(ce_chunk,states[start:start+size],targets[start:start+size],
                                   use_reentrant=False,preserve_rng_state=False)
        return loss,len(targets)

    def loss_sum(self,rows):
        if self.pending_auxiliary is not None:raise RuntimeError('Previous MMA++ auxiliary gradient was not consumed')
        with self.autocast():
            prepared = self._prepare_at_scale(rows,True,self.train_scale)
            hidden,state = self._decoder(prepared,self.train_scale)
            task,count = self._answer_ce(hidden,prepared)
            visual_loss,text_loss = task.new_zeros(()),task.new_zeros(())
            if self.consistency_weight:
                visual,text = self.read_features(hidden,prepared,state)
                scale = float(torch.rand((),device=self.device))*self.train_scale
                with torch.no_grad():
                    reference = self.context_only(self._prepare_at_scale(rows,False,scale,reference=True))
                    ref_hidden,ref_state = self._decoder(reference,scale,reference=True)
                    ref_visual,ref_text = self.read_features(ref_hidden,reference,ref_state)
                visual_loss,text_loss = feature_consistency_sum(visual,text,ref_visual,ref_text)
                self.pending_auxiliary = (self.consistency_weight*(visual_loss+text_loss),len(rows))
                self.loss_statistics['reference_scale_sum'] += scale
                self.loss_statistics['reference_scale_count'] += 1
        for key,value in (('answer_ce_sum',task),('visual_consistency_sum',visual_loss),
                          ('text_consistency_sum',text_loss)):
            self.loss_statistics[key] += float(value.detach())
        self.loss_statistics['answer_tokens'] += count
        self.loss_statistics['consistency_QA'] += len(rows)
        return task,count,prepared[-1]

    @torch.no_grad()
    def generate_one(self,row):
        self.hf_model.eval()
        with self.autocast():
            prepared = self._prepare_at_scale([row],False,self.inference_scale)
            embeds,mask,positions,_,metadata = prepared
            with self.routing.use(self.routes(prepared,self.inference_scale)):
                out = self.hf_model(input_ids=None,inputs_embeds=embeds,attention_mask=mask,
                    position_ids=positions,use_cache=True,return_dict=True)
            generated = []
            for index in range(64):
                token = int(out.logits[0,-1].float().argmax())
                generated.append(token)
                if token==self.tokenizer.eos_token_id or index==63:break
                mask = torch.cat((mask,mask.new_ones((1,1))),dim=1)
                visual = mask.new_zeros((1,1),dtype=torch.bool)
                state = AdapterContext(visual,~visual,self.inference_scale)
                with self.routing.use(state):
                    out = self.hf_model(input_ids=torch.tensor([[token]],device=self.device),attention_mask=mask,
                        position_ids=torch.tensor([[int(mask.sum())-1]],device=self.device),
                        past_key_values=out.past_key_values,use_cache=True,return_dict=True)
        eos = generated[-1]==self.tokenizer.eos_token_id
        return {**metadata[0],'mmapp_inference_scale':self.inference_scale,
            'raw_output':self.tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False),
            'decoded_with_special_tokens':self.tokenizer.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False),
            'generated_token_ids':generated,'generated_token_count':len(generated),
            'stop_reason':'eos' if eos else 'length','reached_length_limit':len(generated)==64}
