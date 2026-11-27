"""Persistent AdamW on fixed original-parameter coordinates, with packed states.

Unselected coordinates have implicit zero moments/counters and are never
written. No trainable module or model parameter is added. Dense decoder/bias
parameters use the same formula with all coordinates active.
"""
import math
import torch


class FixedMaskAdamW(torch.optim.Optimizer):
    def __init__(self, params, indices, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=.1):
        if (not math.isfinite(weight_decay) or weight_decay < 0
                or lr <= 0 or eps <= 0 or any(not 0 <= b < 1 for b in betas)):
            raise ValueError('Invalid AdamW hyperparameters')
        params, indices = list(params), list(indices)
        if len(params) != len(indices):
            raise ValueError('FixedMaskAdamW needs one coordinate layout per parameter')
        self.indices = {}
        for p, idx in zip(params, indices):
            if p.dtype != torch.float32:
                raise ValueError('FixedMaskAdamW requires FP32 parameters')
            if idx is not None:
                if (idx.dtype != torch.int64 or idx.ndim != 1 or idx.device != p.device
                        or not p.is_contiguous() or not len(idx)
                        or idx.min() < 0 or idx.max() >= p.numel()
                        or not torch.equal(idx, idx.unique(sorted=True))):
                    raise ValueError('Invalid fixed parameter coordinates')
                idx = idx.detach().clone()
            self.indices[p] = idx
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError('Sparse gradient tensors are not supported')
                idx = self.indices[p]
                grad = p.grad if idx is None else p.grad.flatten().index_select(0, idx)
                state = self.state[p]
                if not state:
                    state['step'] = torch.zeros_like(grad, dtype=torch.int64)
                    state['exp_avg'] = torch.zeros_like(grad)
                    state['exp_avg_sq'] = torch.zeros_like(grad)
                state['step'].add_(1)
                state['exp_avg'].lerp_(grad, 1-beta1)
                state['exp_avg_sq'].mul_(beta2).addcmul_(grad, grad, value=1-beta2)
                clock = state['step'].float()
                denominator = state['exp_avg_sq'].sqrt() / (1-beta2**clock).sqrt() + group['eps']
                delta = group['lr'] * state['exp_avg'] / (1-beta1**clock) / denominator
                decay = 1 - group['lr'] * group['weight_decay']
                if idx is None:
                    p.mul_(decay)
                    p.sub_(delta)
                else:
                    flat = p.view(-1)
                    flat[idx] = flat[idx] * decay - delta
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for p, state in self.state.items():
            idx = self.indices[p]
            shape = p.shape if idx is None else idx.shape
            if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('Incomplete fixed-mask AdamW state')
            for key, value in state.items():
                if value.shape != shape:
                    raise ValueError('Incompatible packed optimizer coordinate layout')
                state[key] = value.to(device=p.device,
                                      dtype=torch.int64 if key == 'step' else torch.float32, copy=True)
