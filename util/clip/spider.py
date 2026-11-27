"""FP32 SPIDER importance and pretrained-anchor restoration.

Reference: SPIDER/Code/train/SPIDER.py at 197c93454560095ed357e1ebb318c7b2022921fc.
The released implementation accumulates signed gradients (no EMA coefficient).
This module has no VLM dependencies and adds guards for constant tensors, which
occur naturally in the original CLIP block biases and LayerNorm parameters.
"""
import torch


@torch.no_grad()
def importance(value):
    value = value.detach().float().abs()
    if not torch.isfinite(value).all():
        raise FloatingPointError('Nonfinite SPIDER weight or accumulated gradient')
    if not value.any():
        return torch.zeros_like(value)
    std = value.std() if value.numel() > 1 else value.new_zeros(())
    if std == 0:
        return torch.full_like(value, .5)
    if not torch.isfinite(std):
        raise FloatingPointError('Nonfinite SPIDER importance reduction')
    return ((value - value.mean()) / std).sigmoid()


@torch.no_grad()
def selection_mask(general, specialized):
    keep = specialized > general
    mask = torch.zeros_like(general)
    mask[keep] = specialized[keep] / (general[keep] + specialized[keep])
    if keep.any():
        mask.div_(mask[keep].mean()).clamp_(max=1.)
    return mask


class SpiderRestore:
    """One client's device workspace; AdamW itself remains an ordinary optimizer.

    All candidates receive gradients and AdamW states. Zero-mask coordinates
    return to the immutable pretrained anchor, including coordinates received
    from a previous server broadcast. Masks do not imply sparse communication.
    """
    def __init__(self, parameters, anchor, general, gradient_sum):
        self.parameters = parameters
        self.anchor = {n: t.to(parameters[n].device) for n, t in anchor.items()}
        self.general = {n: t.to(parameters[n].device) for n, t in general.items()}
        # Clone even on CPU: an interrupted local round must not commit statistics.
        self.gradient_sum = {n: gradient_sum[n].to(p.device).clone() if n in gradient_sum
                             else torch.zeros_like(p) for n, p in parameters.items()}

    @torch.no_grad()
    def step(self, optimizer):
        for name, parameter in self.parameters.items():
            if parameter.dtype != torch.float32 or parameter.grad is None:
                raise ValueError('SPIDER requires FP32 gradients for every candidate tensor')
            self.gradient_sum[name].add_(parameter.grad)
        optimizer.step()
        nonzero = torch.zeros((), device=next(iter(self.parameters.values())).device, dtype=torch.int64)
        mass = nonzero.to(torch.float64)
        changed = nonzero.clone()
        for name, parameter in self.parameters.items():
            mask = selection_mask(self.general[name], importance(self.gradient_sum[name]))
            # Match official Eq. 6 arithmetic: anchor * (1-M) + updated * M.
            parameter.copy_(self.anchor[name] * (1 - mask) + parameter * mask)
            nonzero += torch.count_nonzero(mask)
            mass += mask.sum(dtype=torch.float64)
            changed += torch.count_nonzero(parameter != self.anchor[name])
        count = sum(p.numel() for p in self.parameters.values())
        return {'nonzero_mask_parameters': int(nonzero), 'mean_mask': float(mass / count),
                'non_anchor_parameters': int(changed), 'candidate_parameters': count}
