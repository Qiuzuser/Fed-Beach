"""Logical tensor traffic and actual single-client training resource costs."""
from contextlib import contextmanager
import copy
import time

import torch


class FederatedCosts:
    def __init__(self, method):
        self.trainable_parameters=sum(p.numel() for p in method.parameters.values())
        self.reference_parameters=method.model.reference_params
        self.shared_parameters=sum(p.numel() for p in method.shared.values())
        self.private_parameters={c:sum(p.numel() for p in state.values()) for c,state in method.private.items()}
        expert_shape=tuple(method.model.ctx.shape) if method.args.alg=='tripclip' else ()
        self.prompt_experts=expert_shape[0] if expert_shape else 0
        self.expert_parameters=method.model.ctx.numel() if expert_shape else 0
        self.rounds=0
        self.training_upload=self.training_download=self.evaluation_upload=self.evaluation_download=0
        self.ga_feedback_upload=self.ga_feedback_download=0
        self.client_seconds={c:0. for c in method.weights}
        self.client_peak_allocated={c:0 for c in method.weights}
        self.client_peak_reserved={c:0 for c in method.weights}
        self.validation_seconds=0.
        self.ga_feedback_seconds=0.
        self.update_auxiliary_statistics(method)

    def update_auxiliary_statistics(self,method):
        """Count extra checkpoint state; derived caches remain in measured VRAM."""
        getter=getattr(method.model,'auxiliary_state_dict',None)
        auxiliary=getter() if getter is not None else {}
        self.fixed_auxiliary={name:{'shape':list(value.shape),'dtype':str(value.dtype),
                                    'elements':value.numel(),'bytes':value.numel()*value.element_size()}
                              for name,value in auxiliary.items()}
        self.private_auxiliary={client:{'elements':sum(t.numel() for t in state.values()),
                                        'bytes':sum(t.numel()*t.element_size() for t in state.values())}
                                for client,state in getattr(method,'private_buffers',{}).items()}
        activity=getattr(method,'parameter_activity',None)
        self.parameter_activity=activity() if activity is not None else None
        if self.parameter_activity is not None:
            self.trainable_parameters=self.parameter_activity['active_parameters']
            self.shared_parameters=self.parameter_activity['shared_active_parameters']
            self.private_parameters={c:self.parameter_activity['private_active_parameters'] for c in method.weights}

    @contextmanager
    def client(self, client, device):
        device=torch.device(device)
        if device.type=='cuda':
            torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        try:
            yield
        finally:
            if device.type=='cuda':
                torch.cuda.synchronize(device)
                self.client_peak_allocated[client]=max(self.client_peak_allocated[client],torch.cuda.max_memory_allocated(device))
                self.client_peak_reserved[client]=max(self.client_peak_reserved[client],torch.cuda.max_memory_reserved(device))
            self.client_seconds[client]+=time.perf_counter()-started

    def communication(self,payloads,evaluation=False,ga_feedback=False):
        up=sum(v[0] for v in payloads.values());down=sum(v[1] for v in payloads.values())
        if ga_feedback:
            if not evaluation:raise ValueError('GA feedback is evaluation traffic')
            self.ga_feedback_upload+=up;self.ga_feedback_download+=down
        if evaluation:
            self.evaluation_upload+=up;self.evaluation_download+=down
        else:
            self.training_upload+=up;self.training_download+=down;self.rounds+=1

    def snapshot(self):
        return {'completed_rounds':self.rounds,'trainable_parameters':self.trainable_parameters,
          'reference_parameters':self.reference_parameters,
          'shared_trainable_parameters':self.shared_parameters,
          'private_trainable_parameters_per_client':dict(self.private_parameters),
          'prompt_experts':self.prompt_experts,
          'expert_trainable_parameters':self.expert_parameters,
          'expert_parameters_per_expert':self.expert_parameters//self.prompt_experts if self.prompt_experts else 0,
          'fixed_auxiliary_state':copy.deepcopy(self.fixed_auxiliary),
          'fixed_auxiliary_tensor_bytes':sum(item['bytes'] for item in self.fixed_auxiliary.values()),
          'private_auxiliary_state_per_client':copy.deepcopy(self.private_auxiliary),
          'parameter_activity':copy.deepcopy(self.parameter_activity),
          'params':f'{self.trainable_parameters/1e6:.2f}M({100*self.trainable_parameters/self.reference_parameters:.2f}%)',
          'training_upload_bytes':self.training_upload,'training_download_bytes':self.training_download,
          'evaluation_upload_bytes':self.evaluation_upload,'evaluation_download_bytes':self.evaluation_download,
          'ga_feedback_upload_bytes':self.ga_feedback_upload,'ga_feedback_download_bytes':self.ga_feedback_download,
          'communication_bytes':self.training_upload+self.training_download+self.evaluation_upload+self.evaluation_download,
          'peak_cuda_bytes':max(self.client_peak_allocated.values(),default=0),
          'peak_reserved_bytes':max(self.client_peak_reserved.values(),default=0),
          'client_peak_allocated':dict(self.client_peak_allocated),'client_peak_reserved':dict(self.client_peak_reserved),
          'client_training_seconds':dict(self.client_seconds),'training_seconds':sum(self.client_seconds.values()),
          'validation_seconds':self.validation_seconds,'ga_feedback_seconds':self.ga_feedback_seconds}

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self,state):
        for key in ('trainable_parameters','reference_parameters'):
            if state[key]!=getattr(self,key):raise ValueError('Efficiency checkpoint has another parameter budget')
        if set(state['client_seconds'])!=set(self.client_seconds):raise ValueError('Efficiency clients differ')
        self.__dict__.update(copy.deepcopy(state))
