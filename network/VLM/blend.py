"""BLEND shared/fused visual paths on the native LLaVA input pipeline.

The local residual projection adapter and dual supervised objectives follow
payamsiabd/BLEND 42d5ccc7f793e31a9896d24a2cccbe964ed93111. Shared
adapters use this project's output-adapter recipe. Visual features are fused
at their native Projector scale, before native AnyRes packing/newline insertion.
"""
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from network.VLM.unified_adapter import AdapterLLaVA, add_visual_block_adapters
from util.vlm.adapter_protocol import WIDTH
from util.vlm.protocol import seed_for


class PrivateProjectionAdapter(nn.Module):
    """Author's x + up(ReLU(down(x))), with identity initialization."""
    def __init__(self, hidden_size, generator, width=WIDTH):
        super().__init__()
        self.down = nn.Linear(hidden_size,width,bias=True,device='meta',dtype=torch.float32).to_empty(device='cpu')
        self.up = nn.Linear(width,hidden_size,bias=True,device='meta',dtype=torch.float32).to_empty(device='cpu')
        self.act = nn.ReLU()
        nn.init.kaiming_normal_(self.down.weight,mode='fan_in',nonlinearity='relu',generator=generator)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, value):
        residual = self.up(self.act(self.down(value.float())))
        return value + residual.to(value.dtype)


def fuse_visual_features(global_features, personal_features, gamma):
    # Eq.(17)'s affine fusion, at the native generative-model input scale.
    # CLIP unit-feature normalization is part of its classification interface;
    # applying it here would rescale every pretrained LLaVA visual token.
    with torch.autocast(device_type=global_features.device.type,enabled=False):
        fused = (1-gamma)*global_features.float()+gamma*personal_features.float()
    return fused.to(global_features.dtype)


def blend_objective(anchor_ce, fusion_ce, coefficient):
    return (1-coefficient)*anchor_ce+coefficient*fusion_ce


def add_shared_visual_adapters(tower, seed):
    return add_visual_block_adapters(tower,seed)


class BLENDLLaVA(AdapterLLaVA):
    def __init__(self,args,native_model=None,tokenizer=None,processor=None):
        super().__init__(args,native_model,tokenizer,processor)
        tower = self.hf_model.get_vision_tower()
        generator = torch.Generator().manual_seed(seed_for(args.seed,'blend_private_projection_adapter'))
        self.private_adapter = PrivateProjectionAdapter(tower.config.hidden_size,generator)
        self.to(device=args.device)
        if args.gradient_checkpointing:
            tower.vision_tower.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.layout.append({'kind':'private_projection_adapter','target':'private_adapter',
            'hidden_size':tower.config.hidden_size,'bottleneck_size':WIDTH,'activation':'ReLU','bias':True,
            'placement':'selected_native_patch_features_before_shared_Projector','up_initialization':'zeros'})
        self.personal = False
        self._captured_features = None
        self._replay_features = None
        self.reset_loss_statistics()
        # Both native backbones call this interface before their own visual
        # packing. No Mistral/CLIP block reads the mutable branch selection.
        self.hf_model.encode_images = self._encode_images

    def set_personal(self,value):
        self.personal = bool(value)

    def train_mode(self):
        super().train_mode()
        if self.args.gradient_checkpointing:
            self.hf_model.get_vision_tower().vision_tower.vision_model.encoder.training = True

    def reset_loss_statistics(self):
        self.loss_statistics = dict(anchor_ce_sum=0.,fusion_ce_sum=0.,answer_ce_sum=0.,answer_tokens=0,
                                    vision_encoder_calls=0,decoder_calls=0,private_adapter_calls=0)

    def _encode_images(self,images):
        if self._replay_features is not None:
            if not self._replay_features:raise RuntimeError('Native BLEND image replay exhausted')
            return self._replay_features.popleft()
        self.loss_statistics['vision_encoder_calls'] += 1
        features = self.hf_model.get_vision_tower()(images)
        projector = self.hf_model.model.mm_projector
        global_features = projector(features)
        if self.personal or self._captured_features is not None:
            self.loss_statistics['private_adapter_calls'] += 1
            personal_features = projector(self.private_adapter(features))
            fused = fuse_visual_features(global_features,personal_features,self.args.blend_gamma)
            if self._captured_features is not None:
                self._captured_features.append(fused)
                return global_features
            return fused
        return global_features

    @staticmethod
    def _tag(prepared,branch):
        return (*prepared[:-1],[{**meta,'blend_branch':branch} for meta in prepared[-1]])

    def prepare(self,rows,training):
        return self._tag(super().prepare(rows,training),'fusion' if self.personal else 'global')

    def paired_prepare(self,rows):
        """Share the vision graph and preprocess once; replay native packing.

        The replay retains autograd. In particular, it cannot detach the fused
        features: both CE branches must update shared visual/Projector weights.
        """
        if self._captured_features is not None or self._replay_features is not None:
            raise RuntimeError('Nested BLEND visual preparation')
        process = self.process_images
        processed = deque()
        def capture_images(*args,**kwargs):
            images = process(*args,**kwargs)
            if isinstance(images,list):images = [x.to(device=self.device,dtype=torch.bfloat16) for x in images]
            else:images = images.to(device=self.device,dtype=torch.bfloat16)
            processed.append(images)
            return images
        def replay_images(*args,**kwargs):
            if not processed:raise RuntimeError('Native BLEND preprocessing replay exhausted')
            return processed.popleft()
        try:
            self._captured_features = []
            self.process_images = capture_images
            anchor = super().prepare(rows,True)
            self._replay_features = deque(self._captured_features)
            self._captured_features = None
            if not self._replay_features:raise RuntimeError('BLEND received no native image features')
            self.process_images = replay_images
            fusion = super().prepare(rows,True)
            if processed or self._replay_features:raise RuntimeError('Native BLEND visual packing changed between branches')
            if any(not torch.equal(anchor[i],fusion[i]) for i in (1,2,3)) or anchor[-1]!=fusion[-1]:
                raise ValueError('BLEND branches must have identical token layout and answer/EOS labels')
            return self._tag(anchor,'global'),self._tag(fusion,'fusion')
        finally:
            self.process_images = process
            self._captured_features = self._replay_features = None

    def _answer_ce(self,prepared):
        embeds,mask,positions,labels,_ = prepared
        self.loss_statistics['decoder_calls'] += 1
        hidden = self.hf_model.model(inputs_embeds=embeds,attention_mask=mask,position_ids=positions,
                                    use_cache=False,return_dict=True).last_hidden_state
        valid = labels[:,1:].ne(-100) & mask[:,1:].bool()
        targets = labels[:,1:][valid]
        if not targets.numel():raise ValueError('BLEND requires answer/EOS supervision')
        states = hidden[:,:-1][valid]
        def ce_chunk(features,labels):
            with self.autocast():logits = self.hf_model.lm_head(features)
            with torch.autocast(device_type=self.device.type,enabled=False):
                return F.cross_entropy(logits.float(),labels,reduction='sum')
        loss = states.new_zeros((),dtype=torch.float32)
        step = self.args.blend_loss_chunk_tokens
        for start in range(0,len(targets),step):
            loss = loss+checkpoint(ce_chunk,states[start:start+step],targets[start:start+step],
                                   use_reentrant=False,preserve_rng_state=False)
        return loss,len(targets)

    def loss_sum(self,rows):
        with self.autocast():
            anchor,fusion = self.paired_prepare(rows)
            anchor_ce,count = self._answer_ce(anchor)
            fusion_ce,fusion_count = self._answer_ce(fusion)
        if count!=fusion_count:raise ValueError('BLEND branch answer counts differ')
        loss = blend_objective(anchor_ce,fusion_ce,self.args.blend_lambda)
        for key,value in (('anchor_ce_sum',anchor_ce),('fusion_ce_sum',fusion_ce),('answer_ce_sum',loss)):
            self.loss_statistics[key] += float(value.detach())
        self.loss_statistics['answer_tokens'] += count
        return loss,count,fusion[-1]
