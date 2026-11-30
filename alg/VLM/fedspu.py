"""FedSPU: active-coordinate aggregation and persistent full local visual/language histories."""
import math
import time

import torch

from alg.VLM.unified import FederatedVLM
from network.VLM.fedspu import DualNeuronSelector
from util.vlm.fedspu import RoundMaskedAdamW,gather,scatter,index_tuple,update_coverage,coverage_count
from util.vlm.protocol import cpu_copy,seed_for
from util.vlm.optimization import round_schedule_scale
from util.vlm.selective_protocol import contract


class FedSPUVLM(FederatedVLM):
    state_version='fedspu_llava_dual_complete_round_v2'

    def __init__(self,args,model,train_counts):
        contract(args)
        self.args,self.model=args,model
        self.counts={int(c):int(n) for c,n in train_counts.items()}
        if not self.counts or any(n<=0 for n in self.counts.values()):raise ValueError('Positive train QA counts required')
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        if any(p.dtype!=torch.float32 for p in self.params.values()):raise ValueError('FP32 masters required')
        self.selector=DualNeuronSelector(model,args.spu_target_fraction)
        self.candidate_names=tuple(self.selector.shapes);self.projector_names=self.selector.always_names
        self.llm_names=tuple(self.selector.language.shapes);self.vision_names=tuple(self.selector.vision.shapes)
        if set(self.params)!=set(self.candidate_names)|set(self.projector_names):raise ValueError('Unexpected trainable scope')
        self.private_names=set(self.candidate_names)  # Overlapping local histories, not disjoint static private factors.
        self.global_state=cpu_copy(self.params)
        self.client_states={c:{n:cpu_copy(self.global_state[n]) for n in self.candidate_names} for c in self.counts}
        self.generators={c:torch.Generator().manual_seed(seed_for(args.seed,args.unseen,c,'vlm_fedspu_neurons')) for c in self.counts}
        self.masks={c:self.selector.sample(g) for c,g in self.generators.items()}
        self.last_training_masks={};self.pending={};self.seen=set();self._active_client=None
        self.steps={c:0 for c in self.counts};self.images={c:0 for c in self.counts}
        self.tokens={c:0 for c in self.counts};self.seconds={c:0. for c in self.counts}
        self.ever={c:{} for c in self.counts};self.ever_global={}
        self.union={c:0 for c in self.counts};self.global_union=0
        self.last_components={};self.last_aggregation={};self.optimizer=None
        self.completed_rounds=0;self.global_evaluations=0
        self.communication=dict(upload=0,download=0,evaluation_upload=0,evaluation_download=0)
        self.peak_cuda_bytes=0;self.peak_cuda_reserved_bytes=0

    def experiment_contract(self):return contract(self.args)

    def parameter_branches(self):
        return {'physical_model_reused':True,
            'server':{'parameters':list(self.params),'backbones':'active_contributor_aggregation','projector':'full_FedAvg'},
            'personal':{'parameters':list(self.candidate_names),'private':True,
                        'history':'FP32 full visual/language candidate history; partial overwrite at broadcast',
                        'projector':'shared_global'},
            'selection':self.selector.contract()}

    def _load_client(self,client):
        self._load({n:self.global_state[n] for n in self.projector_names})
        self._load(self.client_states[client])

    def _step(self,client,worker,count):
        horizon=math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation))
        lr=self.args.lr*round_schedule_scale(self.steps[client],self.completed_rounds,horizon)
        norm=worker.step(count,lr);self.steps[client]+=1
        return lr,norm

    def train_client(self,client,loader,round_idx):
        if (self._active_client is not None or round_idx!=self.completed_rounds
                or client not in self.counts or client in self.seen):
            raise ValueError('Train every visible client exactly once in the current FedSPU round')
        self._active_client=client
        self._load_client(client);self.model.train_mode()
        if self.model.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.model.device);torch.cuda.synchronize(self.model.device)
        start=time.monotonic();loss_sum=0.;tokens=0;images=0;window=0;micro=0;steps=0
        visual_min=math.inf;visual_max=0;lr=0.;grad_norm=0.
        coordinates=self.selector.coordinates(self.masks[client],device=self.model.device)
        worker=RoundMaskedAdamW(self.params,coordinates,self.args.lr,
            device='cpu' if self.args.optimizer_device=='cpu' else self.model.device)
        self.optimizer=worker.optimizer
        try:
            for rows in loader:
                loss,count,metadata=self.model.loss_sum(rows)
                if loss.dtype!=torch.float32 or not torch.isfinite(loss):raise FloatingPointError('Invalid FP32 answer loss')
                loss.backward();loss_sum+=float(loss.detach());tokens+=count;images+=len(rows)
                window+=count;micro+=1
                for m in metadata:
                    visual_min=min(visual_min,m['visual_tokens']);visual_max=max(visual_max,m['visual_tokens'])
                if micro==self.args.accumulation:
                    lr,grad_norm=self._step(client,worker,window);window=0;micro=0;steps+=1
            if micro:lr,grad_norm=self._step(client,worker,window);steps+=1
            if images!=self.counts[client]:raise ValueError('Local epoch did not consume all retained training QA')
            update=cpu_copy(worker.active)
            optimizer_bytes=worker.state_bytes()
            adam_steps=[int(s['step']) for s in worker.optimizer.state.values()]
            if not adam_steps or any(s!=steps for s in adam_steps):raise ValueError('Incomplete per-round Adam updates')
            if any(s[k].dtype!=torch.float32 for s in worker.optimizer.state.values() for k in ('exp_avg','exp_avg_sq')):
                raise ValueError('Adam moments must be FP32')
            self.observe_memory()
        finally:
            worker.close();self.optimizer=None
        # Retain just the active communication payloads until aggregation.
        cpu_coordinates=self.selector.coordinates(self.masks[client])
        for n in self.candidate_names:
            scatter(self.client_states[client][n],cpu_coordinates[n],update[n])
            self.union[client]+=update_coverage(self.ever[client],n,self.selector.shapes[n],cpu_coordinates[n])
            self.global_union+=update_coverage(self.ever_global,n,self.selector.shapes[n],cpu_coordinates[n])
        self.pending[client]=update;self.seen.add(client)
        self.communication['upload']+=self.payload_bytes(self.masks[client])
        if self.model.device.type=='cuda':torch.cuda.synchronize(self.model.device)
        elapsed=time.monotonic()-start
        self.images[client]+=images;self.tokens[client]+=tokens;self.seconds[client]+=elapsed
        self.last_components[client]={
            'client':client,'answer_loss':loss_sum/tokens,'answer_tokens':tokens,'train_QA':images,
            'optimizer_steps_this_round':steps,'adam_step_min':min(adam_steps),'adam_step_max':max(adam_steps),
            'cumulative_steps':self.steps[client],'ending_lr':lr,'unclipped_last_grad_norm':grad_norm,
            'seconds':elapsed,'active_LLM_parameters':self.selector.language.active_count,
            'active_vision_parameters':self.selector.vision.active_count,
            'active_backbone_parameters':self.selector.active_count,
            'projector_parameters':self.selector.always_count,'neuron_fraction':self.selector.rate,'vision_neuron_fraction':self.selector.vision.rate,
            'mask_sha256':self.selector.digest(self.masks[client]),'optimizer_peak_state_bytes':optimizer_bytes,
            'visual_tokens_min':visual_min,'visual_tokens_max':visual_max}
        self._active_client=None
        return dict(self.last_components[client])

    def payload_bytes(self,selection):
        return 4*(self.selector.active_count+self.selector.always_count)+self.selector.index_bytes(selection)

    def aggregate(self):
        if self._active_client is not None or self.seen!=set(self.counts):
            raise ValueError('Aggregate only after all complete visible-client updates')
        coords={c:self.selector.coordinates(self.masks[c]) for c in self.counts}
        covered=0;covered_visual=0
        for name in self.candidate_names:
            # Stream one original tensor at a time: no full 7B numerator/denominator copies.
            numerator=torch.zeros_like(self.global_state[name]);denominator=torch.zeros_like(numerator)
            for client,count in self.counts.items():
                index=index_tuple(coords[client][name])
                numerator[index]+=self.pending[client][name]*count
                denominator[index]+=count
            active=denominator>0;count=int(active.sum());covered+=count
            if name in self.vision_names:covered_visual+=count
            self.global_state[name][active]=numerator[active]/denominator[active]
        for name in self.projector_names:
            self.global_state[name].zero_()
            for client,count in self.counts.items():
                self.global_state[name].add_(self.pending[client][name],alpha=count/sum(self.counts.values()))
        self.last_training_masks=self.masks
        self.masks={c:self.selector.sample(g) for c,g in self.generators.items()}
        for client,selection in self.masks.items():
            for name,coordinate in self.selector.coordinates(selection).items():
                scatter(self.client_states[client][name],coordinate,gather(self.global_state[name],coordinate))
            self.communication['download']+=self.payload_bytes(selection)
        self.completed_rounds+=1;self.pending.clear();self.seen.clear()
        self.last_aggregation={'round':self.completed_rounds,'covered_LLM_coordinates':covered-covered_visual,
            'covered_vision_coordinates':covered_visual,'covered_backbone_coordinates':covered,
            'uncovered':'retain_previous_server','aggregation':'train_QA_weighted_over_active_contributors',
            'P_timing':'after_next_training_mask_partial_download',
            'training_masks':{c:self.selector.digest(s) for c,s in self.last_training_masks.items()},
            'next_masks':{c:self.selector.digest(s) for c,s in self.masks.items()}}
        self.global_model()

    def global_model(self,count_communication=False):
        if count_communication:
            # Current active coordinates and Projector were already broadcast.
            # G needs the remaining global coordinates in a temporary evaluation copy.
            self.global_evaluations+=1
            self.communication['evaluation_download']+=4*len(self.counts)*(self.selector.candidate_count-self.selector.active_count)
        self._load(self.global_state)
        return self.model

    def personal_model(self,client):
        self._load_client(client)
        return self.model

    def efficiency(self):
        active=self.selector.active_count+self.selector.always_count
        dense=self.selector.candidate_count+self.selector.always_count;reference=self.model.reference_parameters
        return {'trainable_parameters':active,'reference_parameters':reference,
            'params':f'{active/1e6:.1f}M({100*active/reference:.2f}%)',
            'shared_parameters':active,'private_parameters_per_client':self.selector.candidate_count-self.selector.active_count,
            'gradient_candidate_parameters':dense,'physical_trainable_parameters':dense,
            'client_LLM_history_parameters':self.selector.language.candidate_count,
            'client_vision_history_parameters':self.selector.vision.candidate_count,
            'inference_trainable_parameters':dense,'inference_params':f'{dense/1e6:.1f}M({100*dense/reference:.2f}%)',
            'communication':dict(self.communication),'communication_bytes':sum(self.communication.values()),
            'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes,
            'client_steps':dict(self.steps),'client_train_QA':dict(self.images),
            'client_answer_tokens':dict(self.tokens),'client_seconds':dict(self.seconds),'optimizer_device':self.args.optimizer_device,
            'activity':{'selector':self.selector.contract(),'active_update_parameters_per_round':active,
                'cumulative_global_backbone_union':self.global_union,
                'client_cumulative_backbone_union':dict(self.union),
                'client_cumulative_total_union':{c:n+(self.selector.always_count if self.completed_rounds else 0) for c,n in self.union.items()},
                'mask_index_bytes_per_client':{c:self.selector.index_bytes(s) for c,s in self.masks.items()},
                'bitpacked_coverage_bytes':sum(v.numel() for s in [self.ever_global,*self.ever.values()] for v in s.values()),
                'optimizer_lifecycle':'new AdamW per client/round, no boundary moments',
                'packed_optimizer_state_bytes_last_client':max((v['optimizer_peak_state_bytes'] for v in self.last_components.values()),default=0),
                'implementation':'dense network derivatives, packed active accumulation; original FP32 masters and CPU client histories',
                'global_evaluation_download':'missing global visual/language complement only; temporary copy, never overwrite personal history'},
            'last_aggregation':self.last_aggregation}

    def state_dict(self):
        if self._active_client is not None or self.seen or self.pending or self.optimizer is not None:
            raise ValueError('Only complete FedSPU rounds after partial broadcast can be saved')
        return {'version':self.state_version,'contract':self.experiment_contract(),'selector':self.selector.contract(),
            'counts':self.counts,'layout':self.model.layout,'global':self.global_state,'clients':self.client_states,
            'masks':self.masks,'last_training_masks':self.last_training_masks,
            'mask_rng':{c:g.get_state().clone() for c,g in self.generators.items()},
            'steps':self.steps,'images':self.images,'tokens':self.tokens,'seconds':self.seconds,
            'ever':self.ever,'ever_global':self.ever_global,'union':self.union,'global_union':self.global_union,
            'completed_rounds':self.completed_rounds,'communication':self.communication,
            'global_evaluations':self.global_evaluations,'optimizer_states':{},
            'last_components':self.last_components,'last_aggregation':self.last_aggregation,
            'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes}

    def load_state_dict(self,state):
        if (not isinstance(state,dict) or state.get('version')!=self.state_version
                or state.get('contract')!=self.experiment_contract() or state.get('selector')!=self.selector.contract()
                or state.get('counts')!=self.counts or state.get('layout')!=self.model.layout):
            raise ValueError('Incompatible FedSPU checkpoint recipe, clients or neuron layout')
        required={'version','contract','selector','counts','layout','global','clients','masks',
            'last_training_masks','mask_rng','steps','images','tokens','seconds','ever','ever_global',
            'union','global_union','completed_rounds','communication','global_evaluations','optimizer_states',
            'last_components','last_aggregation','peak_cuda_bytes','peak_cuda_reserved_bytes'}
        if not required.issubset(state):raise ValueError('Incomplete FedSPU checkpoint')
        rounds=state['completed_rounds']
        if type(rounds) is not int or not 0<=rounds<=self.args.rounds or state['optimizer_states']!={}:
            raise ValueError('Invalid FedSPU round counter or unexpected cross-round optimizer state')
        for field in ('clients','masks','mask_rng','steps','images','tokens','seconds','ever','union'):
            if not isinstance(state[field],dict) or state[field].keys()!=self.counts.keys():
                raise ValueError(f'Missing FedSPU client state: {field}')
        def parameters(values,names):
            if not isinstance(values,dict) or set(values)!=set(names):raise ValueError('Missing original parameter state')
            for n,v in values.items():
                if not torch.is_tensor(v) or v.shape!=self.params[n].shape or v.dtype!=torch.float32 or not torch.isfinite(v).all():
                    raise ValueError(f'Invalid FP32 original parameter: {n}')
        parameters(state['global'],self.params)
        for c,count in self.counts.items():
            parameters(state['clients'][c],self.candidate_names);self.selector.validate(state['masks'][c])
            generator=torch.Generator();generator.set_state(state['mask_rng'][c].cpu())
            expected=rounds*math.ceil(count/(self.args.micro_batch*self.args.accumulation))
            if (state['steps'][c]!=expected or state['images'][c]!=rounds*count
                    or type(state['tokens'][c]) is not int or state['tokens'][c]<rounds*count
                    or not math.isfinite(state['seconds'][c]) or state['seconds'][c]<0):
                raise ValueError('Incomplete FedSPU training counters')
            for n,coordinate in self.selector.coordinates(state['masks'][c]).items():
                if not torch.equal(gather(state['clients'][c][n],coordinate),gather(state['global'][n],coordinate)):
                    raise ValueError('Personal checkpoint has not completed partial broadcast')
        def coverage(values,expected):
            if set(values)!=(set(self.candidate_names) if rounds else set()):raise ValueError('Incomplete activity coverage')
            for n,v in values.items():
                if v.dtype!=torch.uint8 or v.ndim!=1 or v.numel()!=(self.params[n].numel()+7)//8:
                    raise ValueError('Invalid bit-packed activity state')
            if sum(coverage_count(v) for v in values.values())!=expected:raise ValueError('Activity counters disagree')
        for c in self.counts:coverage(state['ever'][c],state['union'][c])
        coverage(state['ever_global'],state['global_union'])
        if rounds:
            if set(state['last_training_masks'])!=set(self.counts) or set(state['last_components'])!=set(self.counts):
                raise ValueError('Missing completed-round FedSPU selection or cost records')
            for c in self.counts:
                self.selector.validate(state['last_training_masks'][c])
                if (state['last_aggregation']['next_masks'][c]!=self.selector.digest(state['masks'][c])
                        or state['last_aggregation']['training_masks'][c]!=self.selector.digest(state['last_training_masks'][c])):
                    raise ValueError('FedSPU training/broadcast mask identities disagree')
            if state['last_aggregation']['round']!=rounds:raise ValueError('Incomplete aggregation record')
        elif state['last_training_masks'] or state['last_components'] or state['last_aggregation']:
            raise ValueError('Unexpected initial-round history')
        evaluations=state['global_evaluations']
        if type(evaluations) is not int or evaluations<0:raise ValueError('Invalid evaluation counter')
        payload=rounds*len(self.counts)*self.payload_bytes(next(iter(self.masks.values())))
        evaluation=4*evaluations*len(self.counts)*(self.selector.candidate_count-self.selector.active_count)
        if state['communication']!=dict(upload=payload,download=payload,evaluation_upload=0,evaluation_download=evaluation):
            raise ValueError('Invalid FedSPU communication accounting')
        for key in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
            if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid GPU memory counter')
        for attr,key in (('global_state','global'),('client_states','clients'),('masks','masks'),
                         ('last_training_masks','last_training_masks'),('steps','steps'),('images','images'),
                         ('tokens','tokens'),('seconds','seconds'),('ever','ever'),('ever_global','ever_global'),
                         ('union','union'),('global_union','global_union'),('completed_rounds','completed_rounds'),
                         ('communication','communication'),('global_evaluations','global_evaluations'),
                         ('last_components','last_components'),('last_aggregation','last_aggregation'),
                         ('peak_cuda_bytes','peak_cuda_bytes'),('peak_cuda_reserved_bytes','peak_cuda_reserved_bytes')):
            setattr(self,attr,cpu_copy(state[key]))
        for c,generator in self.generators.items():generator.set_state(state['mask_rng'][c].cpu())
        self.pending.clear();self.seen.clear();self._active_client=None;self.optimizer=None
        self.global_model()
