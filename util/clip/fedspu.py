"""FedSPU partial-state exchange and strictly masked AdamW workspace."""
import copy
import torch
from torch import nn

from util.clip.protocol import cpu_snapshot,seed_for


class PackedMaskedAdamW:
    """Standard AdamW on active original coordinates; inactive values never decay.

    Packed tensors are temporary workspaces, not registered model parameters.
    Persistent states use full original tensor coordinates on CPU; only active
    slices enter AdamW. Its scalar step belongs to the original tensor, so it
    keeps increasing when the selected coordinates change between rounds.
    """
    def __init__(self,parameters,masks,lr,weight_decay=.01,eps=1e-4,state=None):
        if set(parameters)!=set(masks):raise ValueError('One mask per candidate tensor is required')
        self.parameters=parameters;self.masks=masks
        if any(p.dtype!=torch.float32 or masks[n].dtype!=torch.bool or masks[n].shape!=p.shape
               or masks[n].device!=p.device for n,p in parameters.items()):
            raise ValueError('FP32 candidate parameters need matching boolean masks')
        self.active={n:nn.Parameter(p.detach()[masks[n]].clone()) for n,p in parameters.items()}
        self.optimizer=torch.optim.AdamW(self.active.values(),lr=lr,betas=(.9,.999),eps=eps,weight_decay=weight_decay)
        self.previous=state
        if state is not None:
            packed={'state':{},'param_groups':copy.deepcopy(state['param_groups'])}
            ids=packed['param_groups'][0]['params']
            if len(ids)!=len(parameters):raise ValueError('FedSPU AdamW parameter layout changed')
            for index,(name,p) in zip(ids,parameters.items()):
                saved=state['state'][index]
                mask=masks[name].cpu()
                packed['state'][index]={'step':saved['step'].clone(),
                    'exp_avg':saved['exp_avg'][mask].clone(),
                    'exp_avg_sq':saved['exp_avg_sq'][mask].clone()}
            self.optimizer.load_state_dict(packed)

    def set_lr(self,lr):
        for group in self.optimizer.param_groups:group['lr']=lr

    @torch.no_grad()
    def step(self):
        for name,p in self.parameters.items():
            self.active[name].grad=p.grad[self.masks[name]].detach() if p.grad is not None else None
        self.optimizer.step()
        for name,p in self.parameters.items():p[self.masks[name]]=self.active[name]
        self.optimizer.zero_grad(set_to_none=True)

    def state_bytes(self):
        return sum(t.numel()*t.element_size() for state in self.optimizer.state.values() for t in state.values() if torch.is_tensor(t))

    def state_dict(self):
        """Scatter active moments back; leave all inactive historical moments intact."""
        packed=cpu_snapshot(self.optimizer.state_dict())
        result={'state':{},'param_groups':packed['param_groups']}
        for index,(name,p) in zip(packed['param_groups'][0]['params'],self.parameters.items()):
            if index not in packed['state']:continue
            current=packed['state'][index]
            previous=self.previous['state'][index] if self.previous is not None else None
            saved={'step':current['step']}
            mask=self.masks[name].cpu()
            for key in ('exp_avg','exp_avg_sq'):
                full=previous[key].clone() if previous is not None else torch.zeros(p.shape,dtype=torch.float32)
                full[mask]=current[key]
                saved[key]=full
            result['state'][index]=saved
        return result


class FedSPUExchange:
    """CPU simulation of local histories plus packed-only server contributions."""
    version='clip_fedspu_exchange_v1'

    def __init__(self,initial,selector,weights,seed):
        self.selector=selector;self.weights=dict(weights)
        self.server=cpu_snapshot(initial)
        self.clients={c:cpu_snapshot(initial) for c in weights}
        self.generators={c:torch.Generator().manual_seed(seed_for(seed,'fedspu_mask',c)) for c in weights}
        self.masks={c:selector.sample(g) for c,g in self.generators.items()}
        self.last_masks={};self.rounds=0;self.trained=set();self.numerator=None;self.denominator=None
        self.ever={c:{} for c in weights};self.ever_global={};self.global_union=0
        self.stats={c:{'rounds':0,'active_sum':0,'active_max':0,'union':0} for c in weights}
        self.last_aggregation={}

    def collect(self,client,values):
        if client not in self.weights or client in self.trained or set(values)!=set(self.server):
            raise ValueError('Invalid FedSPU contribution')
        masks=self.selector.masks(self.masks[client])
        if self.numerator is None:
            self.numerator={n:torch.zeros_like(v) for n,v in self.server.items()}
            self.denominator={n:torch.zeros_like(v) for n,v in self.server.items()}
        self.clients[client]=cpu_snapshot(values)
        weight=self.weights[client]
        for name,mask in masks.items():
            self.numerator[name][mask]+=values[name][mask]*weight
            self.denominator[name][mask]+=weight
            if name not in self.ever[client]:self.ever[client][name]=torch.zeros_like(mask)
            if name not in self.ever_global:self.ever_global[name]=torch.zeros_like(mask)
            self.stats[client]['union']+=int((mask&~self.ever[client][name]).sum())
            self.global_union+=int((mask&~self.ever_global[name]).sum())
            self.ever[client][name].logical_or_(mask);self.ever_global[name].logical_or_(mask)
        self.stats[client]['rounds']+=1;self.stats[client]['active_sum']+=self.selector.active_count
        self.stats[client]['active_max']=max(self.stats[client]['active_max'],self.selector.active_count)
        self.trained.add(client)

    def aggregate(self):
        if self.trained!=set(self.weights):raise RuntimeError('FedSPU needs every visible client before aggregation')
        covered=0
        for name in self.server:
            mask=self.denominator[name]>0;covered+=int(mask.sum())
            self.server[name][mask]=self.numerator[name][mask]/self.denominator[name][mask]
        self.numerator=self.denominator=None;self.trained.clear();self.rounds+=1
        self.last_masks=self.masks
        self.masks={c:self.selector.sample(g) for c,g in self.generators.items()}
        for client,selection in self.masks.items():
            for name,mask in self.selector.masks(selection).items():
                self.clients[client][name][mask]=self.server[name][mask]
        self.last_aggregation={'round':self.rounds,'covered_coordinates':covered,
            'aggregation':'sample_weighted_over_active_contributors','uncovered_coordinates':'retain_previous_global',
            'personal_timing':'after_next_round_partial_download',
            'training_masks':{c:self.selector.digest(s) for c,s in self.last_masks.items()},
            'next_masks':{c:self.selector.digest(s) for c,s in self.masks.items()}}
        return copy.deepcopy(self.last_aggregation)

    def payloads(self):
        values=4*self.selector.active_count
        return {c:(values+self.selector.index_bytes(self.last_masks.get(c,self.masks[c])),
                   values+self.selector.index_bytes(self.masks[c])) for c in self.weights}

    def activity(self):
        active=self.selector.active_count;candidate=self.selector.candidate_count
        return {'active_parameters':active,'candidate_parameters':candidate,
                'shared_active_parameters':active,'private_active_parameters':0,
                'client_history_parameters':candidate,'retained_inactive_parameters':candidate-active,
                'neuron_fraction':self.selector.rate,'active_scalar_fraction':active/candidate,
                'completed_rounds':self.rounds,'cumulative_global_union':self.global_union,
                'clients':{c:{**v,'active_mean':v['active_sum']/max(v['rounds'],1)} for c,v in self.stats.items()},
                'mask_index_bytes_per_client':{c:self.selector.index_bytes(s) for c,s in self.masks.items()},
                'dense_mask_state_bytes':sum(t.numel()*t.element_size() for row in self.ever.values() for t in row.values())+
                                         sum(t.numel()*t.element_size() for t in self.ever_global.values()),
                'implementation':'dense_forward_backward; active_coordinate_optimizer_workspace'}

    def contract(self):return {'version':self.version,'selector':self.selector.contract(),'weights':self.weights}

    def state_dict(self):
        if self.trained:raise RuntimeError('FedSPU checkpoints require completed aggregation and partial broadcast')
        return {'contract':self.contract(),'server':self.server,'clients':self.clients,
                'masks':self.masks,'last_masks':self.last_masks,'rounds':self.rounds,
                'mask_rng':{c:g.get_state().clone() for c,g in self.generators.items()},
                'ever':self.ever,'ever_global':self.ever_global,'global_union':self.global_union,
                'stats':self.stats,'last_aggregation':self.last_aggregation}

    def load_state_dict(self,state):
        if state['contract']!=self.contract() or set(state['server'])!=set(self.server):
            raise ValueError('FedSPU scope, neuron budget or clients changed')
        for key in ('clients','masks','mask_rng','ever','stats'):
            if set(state[key])!=set(self.weights):raise ValueError('FedSPU source clients changed')
        for client,values in state['clients'].items():
            if set(values)!=set(self.server) or any(values[n].shape!=self.server[n].shape for n in values):
                raise ValueError('FedSPU local history has incompatible parameter layout')
            self.selector.validate(state['masks'][client])
        for key in ('server','clients','masks','last_masks','ever','ever_global','stats','last_aggregation'):
            setattr(self,key,cpu_snapshot(state[key]))
        self.rounds=int(state['rounds']);self.global_union=int(state['global_union'])
        for c,g in self.generators.items():g.set_state(state['mask_rng'][c].cpu())
        self.numerator=self.denominator=None;self.trained.clear()
