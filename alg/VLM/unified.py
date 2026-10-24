"""Serial-client FedAvg/FedSA/PEGO with persistent FP32 Adam and token accumulation."""
import math
import time
import torch
from util.vlm.protocol import cpu_copy, contract, schedule_scale


class FederatedVLM:
    def __init__(self,args,model,train_counts):
        self.args,self.model=args,model
        self.counts={int(c):int(n) for c,n in train_counts.items()}
        if not self.counts or any(n<=0 for n in self.counts.values()):raise ValueError('Positive train QA counts required')
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        if not self.params or any(p.dtype!=torch.float32 for p in self.params.values()):
            raise ValueError('All trainable master parameters must be FP32')
        self.private_names={n for n in self.params if n.endswith('lora_B')} if args.alg=='fedsalora_vlm' else set()
        self.shared_names=tuple(n for n in self.params if n not in self.private_names)
        self.global_state={n:cpu_copy(self.params[n]) for n in self.shared_names}
        self.private={c:{n:cpu_copy(self.params[n]) for n in self.private_names} for c in self.counts}
        self.opt_params={n:torch.nn.Parameter(cpu_copy(p)) for n,p in self.params.items()} if args.optimizer_device=='cpu' else self.params
        groups=[]
        for projector in (False,True):
            selected=[p for n,p in self.opt_params.items() if ('mm_projector.' in n)==projector]
            if selected:groups.append({'params':selected,'lr':args.projector_lr if projector else args.lr,
                                        'reference_lr':args.projector_lr if projector else args.lr})
        self.optimizer=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        initial=cpu_copy(self.optimizer.state_dict())
        self._optimizer_template=cpu_copy(initial)
        names_by_id={id(p):n for n,p in self.opt_params.items()}
        self._optimizer_names=[[names_by_id[id(p)] for p in group['params']] for group in self.optimizer.param_groups]
        self.optimizers={c:cpu_copy(initial) for c in self.counts}
        self.steps={c:0 for c in self.counts};self.images={c:0 for c in self.counts}
        self.tokens={c:0 for c in self.counts};self.seconds={c:0. for c in self.counts}
        self.completed_rounds=0;self.seen=set();self.accumulator=None
        self._active_client=None
        self.communication={'upload':0,'download':0,'evaluation_upload':0,'evaluation_download':0}
        self.peak_cuda_bytes=0;self.peak_cuda_reserved_bytes=0

    def experiment_contract(self):return contract(self.args)

    def aggregation_weight(self, client, name):return self.counts[client]/sum(self.counts.values())

    def accumulate_auxiliary(self):
        """Optional differently normalized objectives; task gradients stay in p.grad."""
        return None

    def observe_memory(self):
        if self.model.device.type=='cuda':
            self.peak_cuda_bytes=max(self.peak_cuda_bytes,torch.cuda.max_memory_allocated(self.model.device))
            self.peak_cuda_reserved_bytes=max(self.peak_cuda_reserved_bytes,torch.cuda.max_memory_reserved(self.model.device))

    def _load(self,state):
        with torch.no_grad():
            for n,value in state.items():
                if n not in self.params or value.shape!=self.params[n].shape or value.dtype!=torch.float32:
                    raise ValueError(f'Invalid master parameter: {n}')
                self.params[n].copy_(value)

    def _load_client(self,client):
        self._load(self.global_state);self._load(self.private[client])
        if self.args.optimizer_device=='cpu':
            with torch.no_grad():
                for n,p in self.opt_params.items():p.copy_(self.params[n].detach().cpu())
        self.optimizer.load_state_dict(cpu_copy(self.optimizers[client]))
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.params.values():p.grad=None

    def _step(self,client,valid_tokens):
        if valid_tokens<=0:raise ValueError('An accumulation window has no answer tokens')
        for p in self.params.values():
            if p.grad is not None:
                if p.grad.dtype!=torch.float32:raise RuntimeError('Gradient accumulation is not FP32')
                p.grad.div_(valid_tokens)
        regularizer=self.model.regularizer_backward(self.args.pego_lambda,self.args.pego_chunk_rows)
        torch.nn.utils.clip_grad_norm_(list(self.params.values()),1.,error_if_nonfinite=True)
        horizon=self.args.rounds*math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation))
        scale=schedule_scale(self.steps[client],horizon)
        for group in self.optimizer.param_groups:group['lr']=group['reference_lr']*scale
        if self.args.optimizer_device=='cpu':
            for n,p in self.opt_params.items():p.grad=None if self.params[n].grad is None else cpu_copy(self.params[n].grad)
        self.optimizer.step()
        if self.args.optimizer_device=='cpu':
            with torch.no_grad():
                for n,p in self.params.items():p.copy_(self.opt_params[n])
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.params.values():p.grad=None
        self.steps[client]+=1
        return regularizer

    def train_client(self,client,loader,round_idx):
        if self._active_client is not None or round_idx!=self.completed_rounds or client not in self.counts or client in self.seen:
            raise ValueError('Wrong round/client or duplicate client update')
        self._active_client=client
        self._load_client(client);self.model.train_mode()
        if self.model.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.model.device);torch.cuda.synchronize(self.model.device)
        start=time.monotonic();total_loss=0.;total_tokens=0;images=0;window=0;micro=0;reg=0.
        visual_min=math.inf;visual_max=0
        for rows in loader:
            loss,count,metadata=self.model.loss_sum(rows)
            if loss.dtype!=torch.float32 or not torch.isfinite(loss):raise FloatingPointError('Invalid FP32 answer loss')
            self.accumulate_auxiliary()
            loss.backward();window+=count;micro+=1;total_tokens+=count;images+=len(rows)
            total_loss+=float(loss.detach())
            for m in metadata:
                visual_min=min(visual_min,m['visual_tokens']);visual_max=max(visual_max,m['visual_tokens'])
            if micro==self.args.accumulation:
                reg+=self._step(client,window);window=0;micro=0
        if micro:reg+=self._step(client,window)
        if images!=self.counts[client]:raise ValueError('Local epoch did not consume exactly the retained train QA')
        self.optimizers[client]=cpu_copy(self.optimizer.state_dict())
        for entry in self.optimizers[client]['state'].values():
            for name in ('exp_avg','exp_avg_sq'):
                if entry[name].dtype!=torch.float32:raise RuntimeError('Adam moments are not FP32')
        self.private[client]={n:cpu_copy(self.params[n]) for n in self.private_names}
        if self.accumulator is None:self.accumulator={n:torch.zeros_like(v) for n,v in self.global_state.items()}
        for n in self.shared_names:
            self.accumulator[n].add_(self.params[n].detach().cpu(),alpha=self.aggregation_weight(client,n))
        # Keep only client snapshots on CPU between clients; never share Adam states.
        self.optimizer.state.clear()
        self.images[client]+=images;self.tokens[client]+=total_tokens
        if self.model.device.type=='cuda':
            torch.cuda.synchronize(self.model.device)
            self.observe_memory()
        elapsed=time.monotonic()-start;self.seconds[client]+=elapsed;self.seen.add(client)
        self.communication['upload']+=sum(v.numel()*4 for v in self.global_state.values())
        self._active_client=None
        return {'client':client,'answer_loss':total_loss/total_tokens,'answer_tokens':total_tokens,
                'train_QA':images,'cumulative_steps':self.steps[client],'seconds':elapsed,
                'pego_regularization_sum':reg,'visual_tokens_min':visual_min,'visual_tokens_max':visual_max}

    def aggregate(self):
        if self._active_client is not None or self.seen!=set(self.counts):raise ValueError('Aggregate only after every visible client has trained')
        self.global_state=self.accumulator;self.accumulator=None
        self.communication['download']+=len(self.counts)*sum(v.numel()*4 for v in self.global_state.values())
        self.completed_rounds+=1;self.seen.clear();self.global_model()

    def global_model(self,count_communication=False):
        self._load(self.global_state)
        if self.private_names:
            average={n:sum(self.private[c][n] for c in self.counts)/len(self.counts) for n in self.private_names}
            self._load(average)
            if count_communication:
                payload=sum(v.numel()*4 for s in self.private.values() for v in s.values())
                self.communication['evaluation_upload']+=payload
                self.communication['evaluation_download']+=payload
        return self.model

    def personal_model(self,client):
        self._load(self.global_state);self._load(self.private[client]);return self.model

    def efficiency(self):
        trainable=sum(p.numel() for p in self.params.values());reference=self.model.reference_parameters
        shared=sum(self.params[n].numel() for n in self.shared_names)
        return {'trainable_parameters':trainable,'reference_parameters':reference,
            'params':f'{trainable/1e6:.1f}M({100*trainable/reference:.2f}%)',
            'shared_parameters':shared,'private_parameters_per_client':trainable-shared,
            'communication':dict(self.communication),'communication_bytes':sum(self.communication.values()),
            'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes,
            'client_steps':dict(self.steps),
            'client_train_QA':dict(self.images),'client_answer_tokens':dict(self.tokens),
            'client_seconds':dict(self.seconds),'optimizer_device':self.args.optimizer_device}

    def state_dict(self):
        if self._active_client is not None or self.seen or self.accumulator is not None:raise ValueError('Only complete round checkpoints are resumable')
        return {'contract':self.experiment_contract(),'counts':self.counts,'layout':self.model.layout,
            'global':self.global_state,'private':self.private,'optimizers':self.optimizers,
            'steps':self.steps,'images':self.images,'tokens':self.tokens,'seconds':self.seconds,
            'completed_rounds':self.completed_rounds,'communication':self.communication,
            'peak_cuda_bytes':self.peak_cuda_bytes,'peak_cuda_reserved_bytes':self.peak_cuda_reserved_bytes,
            'parameter_shapes':{n:list(p.shape) for n,p in self.params.items()}}

    def validate_state_dict(self,state):
        required={'contract','counts','layout','global','private','optimizers','steps','images','tokens','seconds',
                  'completed_rounds','communication','peak_cuda_bytes','peak_cuda_reserved_bytes','parameter_shapes'}
        if not isinstance(state,dict) or not required.issubset(state):raise ValueError('Incomplete VLM checkpoint')
        if state['contract']!=self.experiment_contract() or state['counts']!=self.counts or state['layout']!=self.model.layout:
            raise ValueError('Incompatible VLM recipe, clients or factor layout')
        if state['parameter_shapes']!={n:list(p.shape) for n,p in self.params.items()}:raise ValueError('Parameter layout changed')
        rounds=state['completed_rounds']
        if type(rounds) is not int or not 0<=rounds<=self.args.rounds:raise ValueError('Invalid completed round counter')
        def parameters(values,names):
            if not isinstance(values,dict) or set(values)!=set(names):raise ValueError('Missing shared/private parameters')
            for name,value in values.items():
                if not torch.is_tensor(value) or value.shape!=self.params[name].shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
                    raise ValueError(f'Invalid FP32 parameter state: {name}')
        parameters(state['global'],self.shared_names)
        for field in ('private','optimizers','steps','images','tokens','seconds'):
            if not isinstance(state[field],dict) or set(state[field])!=set(self.counts):raise ValueError(f'Missing client state: {field}')
        for client in self.counts:
            parameters(state['private'][client],self.private_names)
            if state['images'][client]!=rounds*self.counts[client]:raise ValueError('Incomplete epoch counter')
            updates=math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation))
            expected_steps=rounds*updates
            if state['steps'][client]!=expected_steps:raise ValueError('Invalid scheduler progress')
            if (type(state['tokens'][client]) is not int or state['tokens'][client]<state['images'][client]
                    or not math.isfinite(state['seconds'][client]) or state['seconds'][client]<0):
                raise ValueError('Invalid client cost counters')
            optimizer=state['optimizers'][client]
            if not isinstance(optimizer,dict) or not {'param_groups','state'}<=optimizer.keys():
                raise ValueError('Missing complete client optimizer state')
            groups=optimizer['param_groups'];template=self._optimizer_template['param_groups']
            if len(groups)!=len(template):raise ValueError('Optimizer parameter groups changed')
            expected_ids=set()
            for group,original,names in zip(groups,template,self._optimizer_names):
                if any(group.get(k)!=v for k,v in original.items() if k!='lr'):
                    raise ValueError('Optimizer parameter binding or hyperparameters changed')
                lr=original['reference_lr']*(schedule_scale(expected_steps-1,self.args.rounds*updates) if expected_steps else 1.)
                if group.get('lr')!=lr:raise ValueError('Optimizer LR does not match cumulative schedule')
                for index,name in zip(group['params'],names):
                    expected_ids.add(index)
                    entry=optimizer['state'].get(index)
                    # Native full FT exposes CLIP's unused last block/post-norm;
                    # every LoRA/Prompt/Adapter parameter must have full moments.
                    if not expected_steps or (entry is None and self.args.alg=='fedavg_vlm'):continue
                    if not isinstance(entry,dict) or not {'step','exp_avg','exp_avg_sq'}<=entry.keys():
                        raise ValueError(f'Missing optimizer moments: {name}')
                    if not torch.is_tensor(entry['step']) or entry['step'].numel()!=1 or float(entry['step'])!=expected_steps:
                        raise ValueError('Adam step differs from cumulative client step')
                    for key in ('exp_avg','exp_avg_sq'):
                        value=entry[key]
                        if not torch.is_tensor(value) or value.shape!=self.params[name].shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
                            raise ValueError('Invalid FP32 Adam moment state')
            present=set(optimizer['state'])
            if present-expected_ids or (not expected_steps and present) or (
                    expected_steps and self.args.alg!='fedavg_vlm' and present!=expected_ids):
                raise ValueError('Optimizer state does not cover the trainable parameters')
        communication=state['communication'];fields={'upload','download','evaluation_upload','evaluation_download'}
        if not isinstance(communication,dict) or not fields<=communication.keys() or any(type(v) is not int or v<0 for v in communication.values()):
            raise ValueError('Invalid communication counters')
        payload=rounds*len(self.counts)*sum(self.params[n].numel()*4 for n in self.shared_names)
        if communication['upload']!=payload or communication['download']!=payload:
            raise ValueError('Incomplete training communication counters')
        if self.args.alg=='fedsalora_vlm':
            size=len(self.counts)*sum(self.params[n].numel()*4 for n in self.private_names)
            if communication['evaluation_upload']!=communication['evaluation_download'] or communication['evaluation_upload']%size:
                raise ValueError('Invalid FedSA temporary-B evaluation communication')
        elif communication['evaluation_upload'] or communication['evaluation_download']:
            raise ValueError('Unexpected private evaluation communication')
        for key in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
            if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid GPU memory counter')

    def load_state_dict(self,state):
        self.validate_state_dict(state)
        self.optimizer.state.clear()
        self._load(state['global'])
        for attr,key in (('global_state','global'),('private','private'),('optimizers','optimizers'),
                         ('steps','steps'),('images','images'),('tokens','tokens'),('seconds','seconds'),
                         ('communication','communication'),('completed_rounds','completed_rounds'),('peak_cuda_bytes','peak_cuda_bytes'),
                         ('peak_cuda_reserved_bytes','peak_cuda_reserved_bytes')):
            setattr(self,attr,cpu_copy(state[key]))
        self.seen.clear();self.accumulator=None;self._active_client=None;self.global_model()
