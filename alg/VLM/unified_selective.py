"""Dynamic two-block Layer FT / dense anchored SPIDER on the native VLM runner."""
import math
import time

import torch

from alg.VLM.unified import FederatedVLM
from network.VLM.unified_selective import block_index,visual_block_index
from network.VLM.fedspu import VISION_BLOCK_NAMES,visual_block_info
from util.common.layer_selection import choose_layers
from util.vlm.fedspu import RoundMaskedAdamW
from util.vlm.selective_optimization import LayerGradientProbe,SpiderRoundAdamW
from util.vlm.selective_protocol import contract
from util.vlm.protocol import cpu_copy,rng_state,restore_rng
from util.vlm.optimization import round_schedule_scale


class SelectiveVLM(FederatedVLM):
    """One physical model, a complete global history, no persistent local Adam.

    Candidate histories are FP32, including blocks frozen during a local step.
    Layer FT communicates selected blocks and their union. SPIDER communicates
    all candidates, including coordinates returned to the pretrained anchor.
    """
    state_version='vlm_original_selective_complete_round_v2'

    def __init__(self,args,model,train_counts):
        contract(args)
        if args.alg not in ('selectivelayer_vlm','spider_vlm'):raise ValueError('Unsupported selective engine')
        self.args,self.model=args,model
        self.counts={int(c):int(n) for c,n in train_counts.items()}
        if not self.counts or any(n<=0 for n in self.counts.values()):raise ValueError('Positive train QA counts required')
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        if not self.params or any(p.dtype!=torch.float32 for p in self.params.values()):raise ValueError('FP32 original masters required')
        self.depth=len(model.hf_model.model.layers)
        self.blocks=tuple(sorted({block_index(n) for n in self.params if block_index(n) is not None}))
        expected=tuple(range(self.depth)) if self.is_layer else tuple(range(self.depth-2,self.depth))
        if self.blocks!=expected or self.depth<2:raise ValueError('Wrong original block candidate scope')
        self.projector_names=tuple(n for n in self.params if 'mm_projector.' in n)
        self.vision_names=tuple(n for n in self.params if visual_block_index(n) is not None)
        self.visual_blocks=tuple(sorted({visual_block_index(n) for n in self.vision_names}))
        if self.is_layer:
            if self.vision_names:raise ValueError('Historical Layer FT keeps its original language-only scope')
        else:
            _,_,count,prefix=visual_block_info(model.hf_model,self.depth)
            expected_visual={f'hf_model.{prefix}{i}.{n}' for i in range(max(0,count-2),count) for n in VISION_BLOCK_NAMES}
            if set(self.vision_names)!=expected_visual:raise ValueError('SPIDER needs the final two effective visual blocks')
        if not self.projector_names or any(block_index(n) is None and n not in self.projector_names
                                          and n not in self.vision_names for n in self.params):
            raise ValueError('Only original blocks and full Projector may train')
        self.shared_names=tuple(self.params);self.private_names=set()
        self.global_state=cpu_copy(self.params)
        self.anchor=None if self.is_layer else {n:cpu_copy(p) for n,p in self.global_state.items() if n not in self.projector_names}
        self.steps={c:0 for c in self.counts};self.images={c:0 for c in self.counts}
        self.tokens={c:0 for c in self.counts};self.seconds={c:0. for c in self.counts}
        self.probe_costs={c:dict(QA=0,micro_batches=0,seconds=0.) for c in self.counts}
        self.ever={c:[] for c in self.counts}
        self.completed_rounds=0;self.prepared_round=None;self._active_client=None
        self.pending={};self.seen=set();self.optimizer=None
        self.selected={};self.last_scores={};self.last_components={};self.last_aggregation={}
        self.communication=dict(upload=0,download=0,evaluation_upload=0,evaluation_download=0)
        self.peak_cuda_bytes=0;self.peak_cuda_reserved_bytes=0

    @property
    def is_layer(self):return self.args.alg=='selectivelayer_vlm'

    def experiment_contract(self):return contract(self.args)

    def parameter_branches(self):
        return {'physical_model_reused':True,'server':{'parameters':list(self.params),'dtype':'FP32'},
                'personal':'same post-broadcast global parameters; P=G',
                'candidate_blocks':list(self.blocks),'active_blocks_per_client':2+len(self.visual_blocks),
                'candidate_visual_blocks':list(self.visual_blocks),'projector':'direct full AdamW; no anchor or mask',
                'anchor':'immutable pretrained FP32 candidates' if not self.is_layer else None}

    def _activate(self,blocks):
        self.model.requires_grad_(False)
        for name,p in self.params.items():
            p.requires_grad_(name in self.projector_names or name in self.vision_names or block_index(name) in blocks)
            p.grad=None
        return {n:p for n,p in self.params.items() if p.requires_grad}

    def _sync(self):
        if self.model.device.type=='cuda':torch.cuda.synchronize(self.model.device)

    def prepare_round(self,round_idx,train_loaders):
        if (self.prepared_round is not None or self._active_client is not None or self.seen
                or round_idx!=self.completed_rounds or set(train_loaders)!=set(self.counts)):
            raise ValueError('Prepare once before all complete source-client updates')
        # Set before probing so exceptions cannot produce a resumable partial round.
        self.prepared_round=round_idx
        if not self.is_layer:
            self.selected={c:list(self.blocks) for c in self.counts}
            return
        saved_rng=rng_state()
        try:
            self._load(self.global_state)
            active=self._activate(self.blocks);self.model.train_mode()
            scores={}
            for client,train_loader in train_loaders.items():
                if self.model.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.model.device)
                self._sync();start=time.monotonic();images=batches=0
                probe=LayerGradientProbe(active,self.depth,self.model.device)
                try:
                    for rows in train_loader:
                        loss,count,_=self.model.loss_sum(rows)
                        if loss.dtype!=torch.float32 or not torch.isfinite(loss) or count<1:
                            raise FloatingPointError('Invalid probe answer loss')
                        (loss/count).backward();images+=len(rows);batches+=1
                    if images!=self.counts[client]:raise ValueError('Probe must consume exactly one full train epoch')
                    if not torch.isfinite(probe.scores).all():raise FloatingPointError('Nonfinite layer scores')
                    scores[client]=probe.scores.detach().cpu().tolist()
                    self.observe_memory()
                finally:probe.close()
                self._sync();elapsed=time.monotonic()-start
                cost=self.probe_costs[client]
                cost['QA']+=images;cost['micro_batches']+=batches;cost['seconds']+=elapsed
                self.seconds[client]+=elapsed
            chosen=choose_layers([scores[c] for c in self.counts],[2]*len(self.counts),self.args.sel_balance)
            self.selected={c:layers for c,layers in zip(self.counts,chosen)}
            self.last_scores=scores
            self.communication['upload']+=len(self.counts)*self.depth*4
            self.communication['download']+=len(self.counts)*2*8
        finally:
            restore_rng(saved_rng)
            self.model.zero_grad(set_to_none=True)

    def _step(self,client,worker,tokens):
        horizon=math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation))
        lr=self.args.lr*round_schedule_scale(self.steps[client],self.completed_rounds,horizon)
        norm=worker.step(tokens,lr);self.steps[client]+=1
        return lr,norm

    def train_client(self,client,loader,round_idx):
        if (self._active_client is not None or round_idx!=self.completed_rounds or self.prepared_round!=round_idx
                or client not in self.counts or client in self.seen):
            raise ValueError('Prepare selection then train each source client exactly once')
        self._active_client=client
        self._load(self.global_state)
        active=self._activate(self.selected[client]);self.model.train_mode()
        if self.model.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.model.device)
        self._sync();start=time.monotonic()
        device='cpu' if self.args.optimizer_device=='cpu' else self.model.device
        worker=(RoundMaskedAdamW(active,{},self.args.lr,device) if self.is_layer else
                SpiderRoundAdamW(active,self.anchor,self.args.lr,device,direct_names=self.projector_names))
        self.optimizer=worker.optimizer
        loss_sum=0.;tokens=images=window=micro=steps=0;visual_min=math.inf;visual_max=0
        lr=norm=0.
        try:
            for rows in loader:
                loss,count,metadata=self.model.loss_sum(rows)
                if loss.dtype!=torch.float32 or not torch.isfinite(loss) or count<1:raise FloatingPointError('Invalid FP32 answer loss')
                loss.backward();loss_sum+=float(loss.detach());tokens+=count;images+=len(rows)
                window+=count;micro+=1
                for m in metadata:
                    visual_min=min(visual_min,m['visual_tokens']);visual_max=max(visual_max,m['visual_tokens'])
                if micro==self.args.accumulation:
                    lr,norm=self._step(client,worker,window);steps+=1;window=micro=0
            if micro:lr,norm=self._step(client,worker,window);steps+=1
            if images!=self.counts[client]:raise ValueError('Local epoch must consume all retained training QA')
            adam_steps=[int(s['step']) for s in worker.optimizer.state.values()]
            if len(adam_steps)!=len(active) or any(s!=steps for s in adam_steps):raise ValueError('Incomplete per-round Adam state')
            if any(s[k].dtype!=torch.float32 for s in worker.optimizer.state.values() for k in ('exp_avg','exp_avg_sq')):
                raise ValueError('Adam moments must be FP32')
            self.pending[client]=cpu_copy(worker.active)
            stats={'client':client,'answer_loss':loss_sum/tokens,'answer_tokens':tokens,'train_QA':images,
                'optimizer_steps_this_round':steps,'adam_step_min':min(adam_steps),'adam_step_max':max(adam_steps),
                'cumulative_steps':self.steps[client],'ending_lr':lr,'unclipped_last_grad_norm':norm,
                'selected_blocks':list(self.selected[client]),'selected_visual_blocks':list(self.visual_blocks),
                'active_parameters':sum(p.numel() for p in active.values()),
                'optimizer_state_bytes':worker.state_bytes(),'visual_tokens_min':visual_min,'visual_tokens_max':visual_max}
            if not self.is_layer:
                stats.update(last_step_masks=worker.last_mask_stats,spider_auxiliary_bytes=worker.auxiliary_bytes())
            self.observe_memory()
        finally:
            worker.close();self.optimizer=None
        self._sync();elapsed=time.monotonic()-start
        stats['seconds']=elapsed;self.last_components[client]=stats
        self.steps[client]=stats['cumulative_steps'];self.images[client]+=images;self.tokens[client]+=tokens
        self.seconds[client]+=elapsed
        self.ever[client]=sorted(set(self.ever[client])|set(self.selected[client]))
        self.communication['upload']+=sum(p.numel()*4 for p in active.values())
        self.seen.add(client);self._active_client=None
        return dict(stats)

    def aggregate(self):
        if self._active_client is not None or self.seen!=set(self.counts) or self.prepared_round!=self.completed_rounds:
            raise ValueError('Aggregate only complete, prepared source-client updates')
        updated=[]
        for name,value in self.global_state.items():
            contributors=[c for c in self.counts if name in self.pending[c]]
            if not contributors:continue
            total=sum(self.counts[c] for c in contributors)
            value.zero_()
            for client in contributors:value.add_(self.pending[client][name],alpha=self.counts[client]/total)
            updated.append(name)
        self.communication['download']+=len(self.counts)*sum(self.params[n].numel()*4 for n in updated)
        self.completed_rounds+=1
        self.last_aggregation={'round':self.completed_rounds,'selected_blocks':cpu_copy(self.selected),
            'broadcast_block_union':sorted({block_index(n) for n in updated if block_index(n) is not None}),
            'broadcast_visual_blocks':list(self.visual_blocks),
            'broadcast_parameters':sum(self.params[n].numel() for n in updated),
            'rule':'QA_weighted_selected_contributors' if self.is_layer else 'dense_QA_weighted_including_anchor_coordinates'}
        self.pending.clear();self.seen.clear();self.prepared_round=None
        self.global_model()

    def global_model(self,count_communication=False):
        self._load(self.global_state)
        return self.model

    def personal_model(self,client):
        if client not in self.counts:raise ValueError('Unknown visible client')
        return self.global_model()

    def _block_count(self,blocks):
        return sum(p.numel() for n,p in self.params.items()
                   if block_index(n) in blocks or (blocks and n in self.vision_names))

    def efficiency(self):
        projector=sum(self.params[n].numel() for n in self.projector_names)
        active=max((s['active_parameters'] for s in self.last_components.values()),
                   default=self._block_count(self.blocks[:2])+projector)
        reference=self.model.reference_parameters;union=set(b for v in self.ever.values() for b in v)
        touched=self._block_count(union)+(projector if self.completed_rounds else 0)
        return {'trainable_parameters':active,'reference_parameters':reference,
            'params':f'{active/1e6:.1f}M({100*active/reference:.2f}%)','shared_parameters':active,'private_parameters_per_client':0,
            'gradient_candidate_parameters':sum(p.numel() for p in self.params.values()),
            'inference_trainable_parameters':touched,'inference_params':f'{touched/1e6:.1f}M({100*touched/reference:.2f}%)',
            'communication':dict(self.communication),'communication_bytes':sum(self.communication.values()),
            'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes,
            'client_steps':dict(self.steps),'client_train_QA':dict(self.images),'client_answer_tokens':dict(self.tokens),
            'client_seconds':dict(self.seconds),'optimizer_device':self.args.optimizer_device,
            'activity':{'active_update_parameters_per_round':active,'cumulative_global_parameters':touched,
                'client_cumulative_parameters':{c:self._block_count(v)+(projector if self.completed_rounds else 0) for c,v in self.ever.items()},
                'probe_costs':cpu_copy(self.probe_costs),'probe_seconds_included_in_client_seconds':True,
                'last_scores':cpu_copy(self.last_scores),'last_components':cpu_copy(self.last_components),
                'anchor_parameters':0 if self.anchor is None else sum(p.numel() for p in self.anchor.values()),
                'optimizer_lifecycle':'new per client/round; no moments at complete round boundary'},
            'last_aggregation':cpu_copy(self.last_aggregation)}

    def state_dict(self):
        if self.prepared_round is not None or self._active_client is not None or self.seen or self.pending or self.optimizer is not None:
            raise ValueError('Only complete rounds after aggregation and union broadcast are resumable')
        return {'version':self.state_version,'contract':self.experiment_contract(),'counts':self.counts,'layout':self.model.layout,
            'global':self.global_state,'anchor':self.anchor,'optimizer_states':{},
            'steps':self.steps,'images':self.images,'tokens':self.tokens,'seconds':self.seconds,'probe_costs':self.probe_costs,
            'ever':self.ever,'selected':self.selected,'last_scores':self.last_scores,'last_components':self.last_components,
            'last_aggregation':self.last_aggregation,'completed_rounds':self.completed_rounds,
            'communication':self.communication,'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes}

    def load_state_dict(self,state):
        required={'version','contract','counts','layout','global','anchor','optimizer_states','steps','images','tokens','seconds',
                  'probe_costs','ever','selected','last_scores','last_components','last_aggregation','completed_rounds',
                  'communication','peak_cuda_bytes','peak_cuda_reserved_bytes'}
        if not isinstance(state,dict) or set(state)!=required:raise ValueError('Incomplete Selective checkpoint')
        if (state['version']!=self.state_version or state['contract']!=self.experiment_contract()
                or state['counts']!=self.counts or state['layout']!=self.model.layout or state['optimizer_states']!={}):
            raise ValueError('Incompatible Selective recipe, layout or clients')
        rounds=state['completed_rounds']
        if type(rounds) is not int or not 0<=rounds<=self.args.rounds:raise ValueError('Invalid round counter')
        def parameters(values,names=None):
            if not isinstance(values,dict) or set(values)!=set(self.params if names is None else names):raise ValueError('Incomplete candidate history')
            for name,value in values.items():
                if not torch.is_tensor(value) or value.dtype!=torch.float32 or value.shape!=self.params[name].shape or not torch.isfinite(value).all():
                    raise ValueError('Invalid FP32 candidate: '+name)
        parameters(state['global'])
        if self.anchor is None:
            if state['anchor'] is not None:raise ValueError('Layer FT has no anchor')
        else:
            parameters(state['anchor'],self.anchor)
            if any(not torch.equal(state['anchor'][n].cpu(),v) for n,v in self.anchor.items()):
                raise ValueError('Immutable pretrained SPIDER anchor changed')
        for field in ('steps','images','tokens','seconds','probe_costs','ever'):
            if not isinstance(state[field],dict) or set(state[field])!=set(self.counts):raise ValueError('Missing per-client '+field)
        for client,count in self.counts.items():
            if state['images'][client]!=rounds*count or state['steps'][client]!=rounds*math.ceil(count/(self.args.micro_batch*self.args.accumulation)):
                raise ValueError('Invalid epoch or cumulative schedule counter')
            if type(state['tokens'][client]) is not int or state['tokens'][client]<state['images'][client]:raise ValueError('Invalid token counter')
            if not math.isfinite(state['seconds'][client]) or state['seconds'][client]<0:raise ValueError('Invalid training time')
            cost=state['probe_costs'][client]
            if (set(cost)!={'QA','micro_batches','seconds'} or cost['QA']!=(rounds*count if self.is_layer else 0)
                    or cost['micro_batches']!=(rounds*math.ceil(count/self.args.micro_batch) if self.is_layer else 0)
                    or not math.isfinite(cost['seconds']) or not 0<=cost['seconds']<=state['seconds'][client]):
                raise ValueError('Invalid probe cost counters')
            ever=state['ever'][client]
            if not isinstance(ever,list) or ever!=sorted(set(ever)) or not set(ever)<=set(self.blocks):raise ValueError('Invalid cumulative block history')
        for field in ('selected','last_components'):
            if set(state[field])!=(set(self.counts) if rounds else set()):raise ValueError('Incomplete last round '+field)
        if set(state['last_scores'])!=(set(self.counts) if rounds and self.is_layer else set()):raise ValueError('Missing layer probe scores')
        for client,selection in state['selected'].items():
            if len(selection)!=2 or selection!=sorted(set(selection)) or not set(selection)<=set(state['ever'][client]):
                raise ValueError('Invalid last block selection')
        for scores in state['last_scores'].values():
            if len(scores)!=self.depth or any(not math.isfinite(s) or s<0 for s in scores):raise ValueError('Invalid probe scores')
        if set(state['communication'])!=set(self.communication) or any(type(v) is not int or v<0 for v in state['communication'].values()):
            raise ValueError('Invalid communication accounting')
        for name in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
            if type(state[name]) is not int or state[name]<0:raise ValueError('Invalid memory accounting')
        # Validate everything before changing either physical weights or history.
        for name in ('global','steps','images','tokens','seconds','probe_costs','ever','selected','last_scores',
                     'last_components','last_aggregation','completed_rounds','communication','peak_cuda_bytes','peak_cuda_reserved_bytes'):
            setattr(self,'global_state' if name=='global' else name,cpu_copy(state[name]))
        self.prepared_round=None;self._active_client=None;self.seen.clear();self.pending.clear();self.optimizer=None
        self.model.zero_grad(set_to_none=True)
        self.global_model()
