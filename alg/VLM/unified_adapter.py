"""QA-count-weighted FedAvg, with independent persistent FP32 client AdamW."""
import math
import torch

from alg.VLM.unified import FederatedVLM
from util.vlm.protocol import cpu_copy, schedule_scale
from util.vlm.adapter_protocol import contract


class FedAvgAdapter(FederatedVLM):
    def __init__(self, args, model, train_counts):
        contract(args)
        super().__init__(args, model, train_counts)
        if any('.adapter.' not in name and 'mm_projector.' not in name for name in self.params):
            raise ValueError('Only output Bottleneck Adapters and the complete Projector may train')
        self._optimizer_template = cpu_copy(self.optimizer.state_dict())
        names_by_identity = {id(p):name for name,p in self.opt_params.items()}
        self._optimizer_names = [[names_by_identity[id(p)] for p in group['params']]
                                 for group in self.optimizer.param_groups]

    def experiment_contract(self):
        return contract(self.args)

    def parameter_branches(self):
        return {'physical_model_reused':True,
                'upload':{'parameters':list(self.params), 'shared':True, 'projector':'complete'}}

    def efficiency(self):
        result = super().efficiency()
        result['adapter_parameters'] = sum(p.numel() for n,p in self.params.items() if '.adapter.' in n)
        result['projector_parameters'] = sum(p.numel() for n,p in self.params.items() if 'mm_projector.' in n)
        result.update(physical_trainable_parameters=result['trainable_parameters'],
            inference_trainable_parameters=result['trainable_parameters'], inference_params=result['params'])
        return result

    def load_state_dict(self, state):
        """Reject incomplete moments/counters before changing any model state."""
        required={'global','private','optimizers','steps','images','tokens','seconds',
                  'completed_rounds','communication','peak_cuda_bytes','peak_cuda_reserved_bytes'}
        if not isinstance(state,dict) or not required.issubset(state):
            raise ValueError('Incomplete Adapter checkpoint')
        if (state.get('contract')!=self.experiment_contract() or state.get('counts')!=self.counts
                or state.get('layout')!=self.model.layout
                or state.get('parameter_shapes')!={n:list(p.shape) for n,p in self.params.items()}):
            raise ValueError('Incompatible Adapter recipe, clients or parameter layout')
        rounds=state['completed_rounds']
        if type(rounds) is not int or not 0<=rounds<=self.args.rounds:
            raise ValueError('Invalid Adapter round counter')
        self._validate_parameters(state['global'])
        for name in ('private','optimizers','steps','images','tokens','seconds'):
            if not isinstance(state[name],dict) or state[name].keys()!=self.counts.keys():
                raise ValueError(f'Missing Adapter client state: {name}')
        for client,count in self.counts.items():
            updates=math.ceil(count/(self.args.micro_batch*self.args.accumulation))
            if (state['private'][client] or state['images'][client]!=rounds*count
                    or state['steps'][client]!=rounds*updates):
                raise ValueError('Incomplete Adapter shared branch or training budget')
            if (type(state['tokens'][client]) is not int or state['tokens'][client]<rounds*count
                    or not math.isfinite(state['seconds'][client]) or state['seconds'][client]<0):
                raise ValueError('Invalid Adapter cost counters')
            self._validate_optimizer(state['optimizers'][client],rounds*updates,self.args.rounds*updates)
        payload=sum(p.numel()*4 for p in self.params.values())*len(self.counts)*rounds
        expected=dict(upload=payload,download=payload,evaluation_upload=0,evaluation_download=0)
        if self.args.alg=='feddgga_vlm' and rounds:expected['ga_feedback_upload']=rounds*len(self.counts)*16
        if state['communication']!=expected:raise ValueError('Invalid Adapter communication counters')
        for key in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
            if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid Adapter memory counter')
        super().load_state_dict(state)

    def _validate_parameters(self, values):
        if not isinstance(values,dict) or values.keys() != self.params.keys():
            raise ValueError('Incomplete Adapter/Projector parameter set')
        for name,parameter in self.params.items():
            value=values[name]
            if (not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != torch.float32
                    or not torch.isfinite(value).all()):
                raise ValueError(f'Invalid FP32 Adapter parameter: {name}')

    def _validate_optimizer(self, state, expected_steps, horizon):
        if not isinstance(state,dict):raise ValueError('Invalid Adapter optimizer state')
        template=self._optimizer_template['param_groups']
        groups=state.get('param_groups',[])
        if len(groups) != len(template):raise ValueError('Adapter optimizer groups are incomplete')
        expected_ids=set()
        for group,original,names in zip(groups,template,self._optimizer_names):
            for key,value in original.items():
                if key != 'lr' and group.get(key) != value:
                    raise ValueError(f'Adapter optimizer group changed: {key}')
            rate=original['reference_lr']*(schedule_scale(expected_steps-1,horizon) if expected_steps else 1.)
            if group['lr'] != rate:raise ValueError('Adapter optimizer LR/scheduler counter mismatch')
            for index,name in zip(group['params'],names):
                expected_ids.add(index)
                if not expected_steps:continue
                moment=state.get('state',{}).get(index,{})
                step=moment.get('step')
                if not torch.is_tensor(step) or step.numel()!=1 or float(step)!=expected_steps:
                    raise ValueError('Adapter Adam step is incomplete or mismatched')
                for key in ('exp_avg','exp_avg_sq'):
                    value=moment.get(key)
                    if (not torch.is_tensor(value) or value.shape!=self.params[name].shape
                            or value.dtype!=torch.float32 or not torch.isfinite(value).all()):
                        raise ValueError('Incomplete or invalid FP32 Adapter Adam moments')
        if set(state.get('state',{})) != (expected_ids if expected_steps else set()):
            raise ValueError('Adapter optimizer does not cover the complete trainable branch')
