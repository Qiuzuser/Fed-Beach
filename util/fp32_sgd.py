"""SGD with persistent FP32 master weights and lower precision model copies."""

import torch


class FP32MasterSGD(torch.optim.SGD):
    """Keep compute/gradient dtype unchanged; round only the model copy.

    FedSA has no momentum. The master weights (including sub-BF16 updates)
    must be exported to client snapshots, not reconstructed from model copies.
    """

    def __init__(self, params, lr, weight_decay=0.0):
        self.model_params = list(params)
        masters = [torch.nn.Parameter(p.detach().float().clone())
                   for p in self.model_params]
        self.masters = dict(zip(map(id, self.model_params), masters))
        super().__init__(masters, lr=lr, momentum=0.0,
                         weight_decay=weight_decay, nesterov=False)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for p in self.model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('FP32MasterSGD does not support closures')
        for p in self.model_params:
            self.masters[id(p)].grad = (
                None if p.grad is None else p.grad.detach().float())
        result = super().step()
        for p in self.model_params:
            p.copy_(self.masters[id(p)])
        return result

    @torch.no_grad()
    def load_master_weights(self, named_params, state):
        if named_params.keys() != state.keys():
            raise ValueError('FP32 master parameter keys differ')
        for name, p in named_params.items():
            value = state[name]
            if value.dtype != torch.float32 or value.shape != p.shape:
                raise ValueError(f'Invalid FP32 master weight: {name}')
            self.masters[id(p)].copy_(value)
            p.copy_(value)

    def master_weights(self, named_params):
        return {name: self.masters[id(p)].detach().to('cpu', copy=True)
                for name, p in named_params.items()}
