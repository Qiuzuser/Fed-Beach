"""AdamW with persistent, independently clocked coordinate updates.

Only selected entries of a parameter and its moments/counter are touched.
Dense forward/backward computation is intentionally unchanged.
"""
import math
import torch


class MaskedAdamW(torch.optim.Optimizer):
    def __init__(self, params, masks, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=.1):
        params, masks = list(params), list(masks)
        if len(params) != len(masks):
            raise ValueError('One mask is required per optimizer parameter')
        if (not math.isfinite(weight_decay) or weight_decay < 0
                or lr <= 0 or eps <= 0 or any(not 0 <= b < 1 for b in betas)):
            raise ValueError('Invalid AdamW hyperparameters')
        for p, mask in zip(params, masks):
            if p.dtype != torch.float32:
                raise ValueError('MaskedAdamW requires FP32 trainable parameters')
            if mask is not None and (mask.shape != p.shape or mask.dtype != torch.bool or mask.device != p.device):
                raise ValueError('Masks must be boolean and match parameter shape/device')
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._masks = {p: mask for p, mask in zip(params, masks)}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError('Sparse gradient tensors are not supported')
                selected = self._masks[p]
                state = self.state[p]
                if not state:
                    state['step'] = torch.zeros_like(p, dtype=torch.int64)
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                # None denotes an always-active decoder tensor.
                if selected is None:
                    grad, first, second, clock = p.grad, state['exp_avg'], state['exp_avg_sq'], state['step']
                else:
                    grad = p.grad[selected]
                    first, second, clock = (state[k][selected] for k in ('exp_avg', 'exp_avg_sq', 'step'))
                clock.add_(1)
                first.lerp_(grad, 1 - b1)
                second.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                time = clock.to(dtype=torch.float32)
                correction1, correction2 = 1 - b1 ** time, 1 - b2 ** time
                denominator = second.sqrt() / correction2.sqrt() + group['eps']
                delta = group['lr'] * (first / correction1) / denominator
                decay = 1 - group['lr'] * group['weight_decay']
                if selected is None:
                    p.mul_(decay)
                    p.sub_(delta)
                else:
                    # Inactive parameters, moments and clocks are all untouched.
                    p[selected] = p[selected] * decay - delta
                    state['exp_avg'][selected] = first
                    state['exp_avg_sq'][selected] = second
                    state['step'][selected] = clock
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for p, state in self.state.items():
            if set(state) != {'step', 'exp_avg', 'exp_avg_sq'}:
                raise ValueError('MaskedAdamW requires complete moments and coordinate counters')
            for key in state:
                if state[key].shape != p.shape:
                    raise ValueError('MaskedAdamW checkpoint uses an incompatible coordinate layout')
                dtype = torch.int64 if key == 'step' else torch.float32
                state[key] = state[key].to(device=p.device, dtype=dtype, copy=True)
