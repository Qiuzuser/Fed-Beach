"""SPIDER released importance rule, without VLM/Transformers dependencies.

Reference: WenkeHuang/SPIDER@197c934, Code/train/SPIDER.py.
"""
import torch


def importance(value):
    """Absolute value, per-tensor sample standardization, then sigmoid."""
    value = value.detach().float().abs()
    if not torch.isfinite(value).all():
        raise FloatingPointError('Nonfinite SPIDER importance input')
    if not value.any():
        return torch.zeros_like(value)
    std = value.std() if value.numel() > 1 else value.new_zeros(())
    # Released code divides by zero for constant norm/bias tensors. The
    # zero-deviation limit is sigmoid(0)=0.5, including singleton tensors.
    if std == 0:
        return torch.full_like(value, .5)
    return ((value - value.mean()) / std).sigmoid()


def selection_mask(general, specialized):
    """Strict specialized > general, normalize positive weights, cap at 1."""
    keep = specialized > general
    mask = torch.zeros_like(general)
    mask[keep] = specialized[keep] / (general[keep] + specialized[keep])
    if keep.any():
        mask.div_(mask[keep].mean()).clamp_(max=1.)
    return mask
