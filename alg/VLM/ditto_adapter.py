"""Ditto with complete private Adapter+Projector copies and round-start anchors.

One physical backbone is reused sequentially. Both logical branches retain
their own FP32 parameters, Adam moments and cumulative optimizer steps.
"""
from collections.abc import Iterator
from contextlib import contextmanager
import math
import time

import torch
from torch.utils.data import DataLoader

from alg.VLM.unified_adapter import FedAvgAdapter
from util.vlm.protocol import cpu_copy, schedule_scale, seed_for


@torch.no_grad()
def add_proximal_gradient(parameters, anchor, coefficient):
    """Add d/dv [lambda/2 * SUM ||v-w_t||^2] after CE token normalization."""
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError('Ditto coefficient must be finite and nonnegative')
    if coefficient == 0:
        return 0.
    if anchor is None or parameters.keys() != anchor.keys():
        raise ValueError('Ditto anchor must cover every Adapter and Projector parameter')
    squared = next(iter(parameters.values())).new_zeros((), dtype=torch.float32)
    for name, parameter in parameters.items():
        center = anchor[name]
        if parameter.dtype != torch.float32 or center.dtype != torch.float32 or center.shape != parameter.shape:
            raise ValueError(f'Invalid FP32 Ditto parameter/anchor: {name}')
        difference = parameter.detach() - center.detach()
        squared.add_(difference.square().sum())
        if parameter.grad is None:
            parameter.grad = difference.mul(coefficient)
        else:
            if parameter.grad.dtype != torch.float32:
                raise ValueError('Ditto accumulated gradients must be FP32')
            parameter.grad.add_(difference, alpha=coefficient)
    value = .5 * coefficient * float(squared)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite Ditto proximal objective')
    return value


class DittoAdapter(FedAvgAdapter):
    STATE_VERSION = 'ditto_adapter_branches_v1'

    def __init__(self, args, model, train_counts):
        if args.alg != 'ditto_vlm':
            raise ValueError('DittoAdapter requires --alg ditto_vlm')
        super().__init__(args, model, train_counts)
        self.personal_states = {c:cpu_copy(self.global_state) for c in self.counts}
        self.personal_optimizers = {c:cpu_copy(self.optimizers[c]) for c in self.counts}
        self.personal_steps = {c:0 for c in self.counts}
        self.personal_images = {c:0 for c in self.counts}
        self.personal_tokens = {c:0 for c in self.counts}
        self.personal_seconds = {c:0. for c in self.counts}
        self.last_components = {}
        self._active_client = None

    def parameter_branches(self):
        return {
            'physical_model_reused':True,
            'upload':{'parameters':list(self.params), 'shared':True, 'projector':'complete'},
            'personal':{'parameters':list(self.params), 'private':True, 'projector':'complete_and_retained'},
        }

    def _branch_state(self, branch):
        if branch == 'upload':
            return self.optimizers,self.steps,self.images,self.tokens,self.seconds
        if branch == 'personal':
            return (self.personal_optimizers,self.personal_steps,self.personal_images,
                    self.personal_tokens,self.personal_seconds)
        raise ValueError(f'Unknown Ditto branch: {branch}')

    @contextmanager
    def _personal_randomness(self, client, round_idx):
        devices = []
        if self.model.device.type == 'cuda':
            devices = [self.model.device.index if self.model.device.index is not None else torch.cuda.current_device()]
        # Personal training cannot perturb the common upload dropout stream.
        with torch.random.fork_rng(devices=devices):
            seed = seed_for(self.args.seed,self.args.unseen,client,round_idx,'ditto_personal_dropout')
            torch.random.default_generator.manual_seed(seed)
            for device in devices:torch.cuda.default_generators[device].manual_seed(seed)
            yield

    def _personal_loader(self, loader, client, round_idx):
        if isinstance(loader, Iterator):
            raise TypeError('Ditto needs a reiterable full-epoch loader for its two branches')
        if not isinstance(loader, DataLoader):
            return loader
        if loader.batch_size is None or loader.drop_last or loader.num_workers != 0:
            raise ValueError('Use the common VLM QA loader (batching, no dropped tail, zero workers)')
        generator = torch.Generator().manual_seed(
            seed_for(self.args.seed,self.args.unseen,client,round_idx,'ditto_personal_order'))
        return DataLoader(loader.dataset,batch_size=loader.batch_size,shuffle=True,drop_last=False,
            num_workers=0,collate_fn=loader.collate_fn,pin_memory=loader.pin_memory,generator=generator)

    def _optimizer_step(self, client, branch, valid_tokens, anchor):
        if valid_tokens <= 0:
            raise ValueError('Ditto update has no supervised answer/EOS tokens')
        for parameter in self.params.values():
            if parameter.grad is not None:
                if parameter.grad.dtype != torch.float32:
                    raise RuntimeError('Ditto gradient accumulation must be FP32')
                parameter.grad.div_(valid_tokens)
        proximal = add_proximal_gradient(self.params,anchor,self.args.ditto_lambda) if branch == 'personal' else 0.
        torch.nn.utils.clip_grad_norm_(list(self.params.values()),1.,error_if_nonfinite=True)
        steps = self._branch_state(branch)[1]
        horizon = self.args.rounds * math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation))
        scale = schedule_scale(steps[client],horizon)
        for group in self.optimizer.param_groups:group['lr']=group['reference_lr']*scale
        if self.args.optimizer_device == 'cpu':
            for name,parameter in self.opt_params.items():
                parameter.grad = None if self.params[name].grad is None else cpu_copy(self.params[name].grad)
        self.optimizer.step()
        if self.args.optimizer_device == 'cpu':
            with torch.no_grad():
                for name,parameter in self.params.items():parameter.copy_(self.opt_params[name])
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.params.values():parameter.grad=None
        steps[client]+=1
        return proximal

    def _train_branch(self, client, loader, branch):
        if self.model.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.model.device)
            torch.cuda.synchronize(self.model.device)
        start = time.monotonic()
        optimizers,steps,images,tokens,seconds = self._branch_state(branch)
        self._load(self.global_state if branch == 'upload' else self.personal_states[client])
        if self.args.optimizer_device == 'cpu':
            with torch.no_grad():
                for name,parameter in self.opt_params.items():parameter.copy_(self.params[name].detach().cpu())
        self.optimizer.load_state_dict(cpu_copy(optimizers[client]))
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.params.values():parameter.grad=None
        anchor = ({name:value.detach().to(device=self.model.device,dtype=torch.float32,copy=True)
                   for name,value in self.global_state.items()}
                  if branch == 'personal' and self.args.ditto_lambda > 0 else None)
        self.model.train_mode()
        initial_steps = steps[client]
        loss_sum = 0.;token_count = 0;qa_count = 0
        window_tokens = 0;window_loss = 0.;micro = 0;proximal_sum = 0.;objective_sum = 0.
        visual_min = math.inf;visual_max = 0
        for rows in loader:
            loss,count,metadata = self.model.loss_sum(rows)
            if loss.dtype != torch.float32 or not torch.isfinite(loss):
                raise FloatingPointError(f'Invalid FP32 Ditto {branch} answer loss')
            loss.backward()
            value = float(loss.detach())
            loss_sum+=value;window_loss+=value;token_count+=count;window_tokens+=count
            qa_count+=len(rows);micro+=1
            for item in metadata:
                visual_min=min(visual_min,item['visual_tokens']);visual_max=max(visual_max,item['visual_tokens'])
            if micro == self.args.accumulation:
                proximal=self._optimizer_step(client,branch,window_tokens,anchor)
                proximal_sum+=proximal;objective_sum+=window_loss/window_tokens+proximal
                micro=0;window_tokens=0;window_loss=0.
        if micro:
            proximal=self._optimizer_step(client,branch,window_tokens,anchor)
            proximal_sum+=proximal;objective_sum+=window_loss/window_tokens+proximal
        updates=steps[client]-initial_steps
        if qa_count != self.counts[client] or updates != math.ceil(self.counts[client]/(self.args.micro_batch*self.args.accumulation)):
            raise ValueError(f'Ditto {branch} must consume exactly one complete local epoch')
        optimizers[client]=cpu_copy(self.optimizer.state_dict())
        for entry in optimizers[client]['state'].values():
            if any(entry[k].dtype != torch.float32 for k in ('exp_avg','exp_avg_sq')):
                raise RuntimeError('Ditto Adam moments must stay FP32')
        solution={name:cpu_copy(parameter) for name,parameter in self.params.items()}
        self.optimizer.state.clear()
        images[client]+=qa_count;tokens[client]+=token_count
        if self.model.device.type == 'cuda':torch.cuda.synchronize(self.model.device)
        self.observe_memory()
        elapsed=time.monotonic()-start;seconds[client]+=elapsed
        return solution,{
            'answer_loss':loss_sum/token_count,'answer_tokens':token_count,'train_QA':qa_count,
            'optimizer_steps':updates,'cumulative_steps':steps[client],'seconds':elapsed,
            'proximal_sum_over_steps':proximal_sum,'proximal_mean_per_step':proximal_sum/updates,
            'mean_update_objective':objective_sum/updates,
            'visual_tokens_min':visual_min,'visual_tokens_max':visual_max,
        }

    def train_client(self, client, loader, round_idx):
        if (round_idx != self.completed_rounds or client not in self.counts or client in self.seen
                or self._active_client is not None):
            raise ValueError('Wrong round/client, duplicate update or incomplete Ditto branch')
        personal_loader=self._personal_loader(loader,client,round_idx)
        self._active_client=client
        upload,upload_stats=self._train_branch(client,loader,'upload')
        with self._personal_randomness(client,round_idx):
            personal,personal_stats=self._train_branch(client,personal_loader,'personal')
        self.personal_states[client]=personal
        if self.accumulator is None:
            self.accumulator={name:torch.zeros_like(value) for name,value in self.global_state.items()}
        for name in self.shared_names:
            self.accumulator[name].add_(upload[name],alpha=self.aggregation_weight(client,name))
        self.communication['upload']+=sum(value.numel()*4 for value in upload.values())
        self.seen.add(client);self._active_client=None
        self.last_components[client]={'client':client,'answer_loss':upload_stats['answer_loss'],
            'personal_answer_loss':personal_stats['answer_loss'],
            'train_QA':upload_stats['train_QA']+personal_stats['train_QA'],
            'branches':{'upload':upload_stats,'personal':personal_stats}}
        return self.last_components[client]

    def aggregate(self):
        if self._active_client is not None:
            raise RuntimeError('Cannot aggregate a partially trained Ditto client')
        # Parent broadcasts only global_state. personal_states are never replaced.
        super().aggregate()

    def global_model(self, count_communication=False):
        self._load(self.global_state)
        return self.model

    def personal_model(self, client):
        self._load(self.personal_states[client])
        return self.model

    def efficiency(self):
        result=super().efficiency()
        single=result['trainable_parameters'];reference=result['reference_parameters']
        per_branch={'trainable_parameters':single,'adapter_parameters':result['adapter_parameters'],
                    'projector_parameters':result['projector_parameters']}
        result.update(trainable_parameters=2*single,private_parameters_per_client=single,
            physical_trainable_parameters=single,inference_trainable_parameters=single,
            params=f'{2*single/1e6:.1f}M({200*single/reference:.2f}%)',
            inference_params=f'{single/1e6:.1f}M({100*single/reference:.2f}%)',
            adapter_parameters=2*per_branch['adapter_parameters'],
            projector_parameters=2*per_branch['projector_parameters'],parameters_per_branch=per_branch)
        result['branch_training']={}
        for client in self.counts:
            result['branch_training'][client]={}
            for branch in ('upload','personal'):
                _,steps,images,tokens,seconds=self._branch_state(branch)
                result['branch_training'][client][branch]={
                    'steps':steps[client],'train_QA':images[client],'answer_tokens':tokens[client],
                    'seconds':seconds[client],'epochs':images[client]/self.counts[client]}
            for key,global_values,personal_values in (
                ('client_steps',self.steps,self.personal_steps),('client_train_QA',self.images,self.personal_images),
                ('client_answer_tokens',self.tokens,self.personal_tokens),('client_seconds',self.seconds,self.personal_seconds)):
                result[key][client]=global_values[client]+personal_values[client]
        return result

    def state_dict(self):
        if self._active_client is not None:
            raise ValueError('Only complete Ditto rounds are resumable')
        state=super().state_dict()
        state.pop('private')  # Disjoint private factors are a FedSA concept; Ditto has a full second copy.
        state.update(state_version=self.STATE_VERSION,personal=self.personal_states,
            personal_optimizers=self.personal_optimizers,personal_steps=self.personal_steps,
            personal_images=self.personal_images,personal_tokens=self.personal_tokens,
            personal_seconds=self.personal_seconds,last_components=self.last_components,
            parameter_branches=self.parameter_branches())
        return state

    def load_state_dict(self, state):
        required={'global','personal','optimizers','steps','images','tokens','seconds',
                  'personal_optimizers','personal_steps','personal_images','personal_tokens',
                  'personal_seconds','last_components','communication','peak_cuda_bytes','peak_cuda_reserved_bytes'}
        if not isinstance(state,dict) or not required.issubset(state):
            raise ValueError('Incomplete Ditto checkpoint')
        if (state.get('state_version')!=self.STATE_VERSION or state.get('contract')!=self.experiment_contract()
                or state.get('counts')!=self.counts or state.get('layout')!=self.model.layout
                or state.get('parameter_branches')!=self.parameter_branches()
                or state.get('parameter_shapes')!={n:list(p.shape) for n,p in self.params.items()}):
            raise ValueError('Incompatible Ditto recipe, clients, branch mapping or parameter layout')
        rounds=state.get('completed_rounds')
        if type(rounds) is not int or not 0<=rounds<=self.args.rounds:
            raise ValueError('Invalid Ditto round counter')
        if not isinstance(state['last_components'],dict) or set(state['last_components']) != (set(self.counts) if rounds else set()):
            raise ValueError('Ditto branch training records are incomplete')
        for key in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
            if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid Ditto memory counter')
        for name in ('personal','optimizers','steps','images','tokens','seconds','personal_optimizers',
                     'personal_steps','personal_images','personal_tokens','personal_seconds'):
            if not isinstance(state.get(name),dict) or set(state[name])!=set(self.counts):
                raise ValueError(f'Missing Ditto client/branch state: {name}')
        self._validate_parameters(state['global'])
        for client,count in self.counts.items():
            self._validate_parameters(state['personal'][client])
            updates=math.ceil(count/(self.args.micro_batch*self.args.accumulation))
            for prefix in ('','personal_'):
                if state[prefix+'images'][client]!=rounds*count or state[prefix+'steps'][client]!=rounds*updates:
                    raise ValueError('Ditto branch did not complete the saved training budget')
                if (type(state[prefix+'tokens'][client]) is not int or state[prefix+'tokens'][client]<rounds*count
                        or not math.isfinite(state[prefix+'seconds'][client]) or state[prefix+'seconds'][client]<0):
                    raise ValueError('Invalid Ditto branch cost counters')
                self._validate_optimizer(state[prefix+'optimizers'][client],rounds*updates,self.args.rounds*updates)
            if state['tokens'][client]!=state['personal_tokens'][client]:
                raise ValueError('Ditto branches did not see the same complete QA epochs')
        payload=sum(p.numel()*4 for p in self.params.values())*len(self.counts)*rounds
        if state['communication']!=dict(upload=payload,download=payload,evaluation_upload=0,evaluation_download=0):
            raise ValueError('Invalid Ditto communication counters')
        parent_state=dict(state)
        parent_state['private']={c:{} for c in self.counts}
        super().load_state_dict(parent_state)
        for attr,key in (('personal_states','personal'),('personal_optimizers','personal_optimizers'),
                         ('personal_steps','personal_steps'),('personal_images','personal_images'),
                         ('personal_tokens','personal_tokens'),('personal_seconds','personal_seconds'),
                         ('last_components','last_components')):
            setattr(self,attr,cpu_copy(state[key]))
        self._active_client=None
        self.global_model()
