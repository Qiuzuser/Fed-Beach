"""Grouped PEGO for every Mistral attention/FFN projection.

Regularization follows the official code's W @ D.T and D_i @ D_j.T
elementwise L1 sums. Large FFN output-square matrices are evaluated in row
tiles, including their exact first-order backward; no norm approximation.
"""
import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from network.common.pego import PEGOGroup


PEGO_TARGETS = {
    'self_attn': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
    'mlp': ('gate_proj', 'up_proj', 'down_proj'),
}


class _TiledProductL1(torch.autograd.Function):
    """sum(abs(left @ right.T)), without retaining an output-square tensor."""
    @staticmethod
    def forward(ctx, left, right, chunk_rows):
        if chunk_rows < 1:
            raise ValueError('PEGO chunk rows must be positive')
        ctx.save_for_backward(left, right)
        ctx.chunk_rows = chunk_rows
        result = left.new_zeros(())
        for start in range(0, left.shape[0], chunk_rows):
            result.add_((left[start:start + chunk_rows] @ right.T).abs().sum())
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        left, right = ctx.saved_tensors
        grad_left = torch.zeros_like(left)
        grad_right = torch.zeros_like(right)
        for start in range(0, left.shape[0], ctx.chunk_rows):
            block = left[start:start + ctx.chunk_rows]
            sign = (block @ right.T).sign()
            grad_left[start:start + ctx.chunk_rows] = sign @ right
            grad_right.add_(sign.T @ block)
        return grad_left * grad_output, grad_right * grad_output, None


def _projection_penalties(weight, chunk_rows, *factors):
    with torch.autocast(device_type=weight.device.type, enabled=False):
        groups = len(factors) // 2
        a = [v.float() for v in factors[:groups]]
        b = [v.float() for v in factors[groups:]]
        w = weight.float()
        preserve, diversify = w.new_zeros(()), w.new_zeros(())
        for i in range(groups):
            preserve = preserve + _TiledProductL1.apply(w @ a[i].T, b[i], chunk_rows)
            for j in range(i + 1, groups):
                diversify = diversify + _TiledProductL1.apply(
                    b[i] @ (a[i] @ a[j].T), b[j], chunk_rows)
        return preserve, diversify


class MistralPEGOLinear(nn.Module):
    def __init__(self, linear, r=4, groups=4):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.adapter = PEGOGroup(linear.in_features, linear.out_features, r, groups)
        self.adapter.to(device=linear.weight.device, dtype=linear.weight.dtype)

    def forward(self, x):
        return self.linear(x) + self.adapter(x)

    def penalties(self, chunk_rows=256):
        # Save only BF16 W and small factors across projections; recompute FP32
        # weight conversion and products during backward. No 7B FP32 replica.
        factors = (*self.adapter.lora_A, *self.adapter.lora_B)
        if torch.is_grad_enabled() and any(v.requires_grad for v in factors):
            return checkpoint(_projection_penalties, self.linear.weight, chunk_rows,
                              *factors, use_reentrant=False, preserve_rng_state=False)
        return _projection_penalties(self.linear.weight, chunk_rows, *factors)


def inject_mistral_pego(mistral, r=4, groups=4):
    for index, layer in enumerate(mistral.layers):
        for parent, names in PEGO_TARGETS.items():
            for name in names:
                container = getattr(layer, parent)
                original = getattr(container, name, None)
                if not isinstance(original, nn.Linear):
                    raise ValueError(f'PEGO requires Linear at layer {index}.{parent}.{name}')
                setattr(container, name, MistralPEGOLinear(original, r, groups))


def pego_vlm_penalties(model, chunk_rows=256):
    penalties = [m.penalties(chunk_rows) for m in model.modules()
                 if isinstance(m, MistralPEGOLinear)]
    if not penalties:
        raise ValueError('Model has no PEGO Mistral projections')
    preserve, diversify = zip(*penalties)
    return torch.stack(preserve).sum(), torch.stack(diversify).sum()
