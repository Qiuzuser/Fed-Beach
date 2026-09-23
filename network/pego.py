"""PEGO groups on both CLIP towers, with the official code's L1 penalties.

Reference: JudgingH/PEGO fb8700b4b92b0db168e1fb56b54d1631026c4f11.
The published code uses W @ delta.T and delta_i @ delta_j.T. The paper
prints a different transpose convention; we deliberately follow the code.
"""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _orthogonal_penalties(weight, *factors):
    """Exact elementwise L1 sums, reassociated to avoid cubic dense products."""
    with torch.autocast(device_type=weight.device.type, enabled=False):
        count = len(factors) // 2
        a = [p.float() for p in factors[:count]]
        b = [p.float() for p in factors[count:]]
        w = weight.float()
        preserve = w.new_zeros(())
        diversify = w.new_zeros(())
        for i in range(count):
            # W (B_i A_i)^T = (W A_i^T) B_i^T.
            preserve = preserve + ((w @ a[i].T) @ b[i].T).abs().sum()
            for j in range(i + 1, count):
                # (B_i A_i)(B_j A_j)^T = B_i (A_i A_j^T) B_j^T.
                diversify = diversify + ((b[i] @ (a[i] @ a[j].T)) @ b[j].T).abs().sum()
        return preserve, diversify


class PEGOGroup(nn.Module):
    """N independently initialized rank-r updates, summed without scaling."""
    def __init__(self, in_features, out_features, r=4, groups=4):
        super().__init__()
        if r <= 0 or groups <= 0:
            raise ValueError('PEGO rank and group count must be positive')
        self.r, self.groups = r, groups
        self.lora_A = nn.ParameterList([
            nn.Parameter(torch.empty(r, in_features)) for _ in range(groups)])
        self.lora_B = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, r)) for _ in range(groups)])
        for a in self.lora_A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def forward(self, x):
        return sum((x @ a.T) @ b.T for a, b in zip(self.lora_A, self.lora_B))

    def penalties(self, weight, recompute=True):
        factors = (*self.lora_A, *self.lora_B)
        if recompute and torch.is_grad_enabled() and any(p.requires_grad for p in factors):
            # Do not retain hundreds of dense L1 intermediates across 24 layers.
            return checkpoint(_orthogonal_penalties, weight, *factors,
                              use_reentrant=False, preserve_rng_state=False)
        return _orthogonal_penalties(weight, *factors)


class PEGOLinear(nn.Module):
    def __init__(self, linear, r=4, groups=4):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.adapter = PEGOGroup(linear.in_features, linear.out_features, r, groups)

    def forward(self, x):
        return self.linear(x) + self.adapter(x)

    def projection_groups(self):
        yield self.linear.weight, self.adapter


class PEGOQKVLinear(nn.Module):
    def __init__(self, linear, r=4, groups=4):
        super().__init__()
        if linear.out_features % 3:
            raise ValueError('fused QKV output must be divisible by three')
        self.linear = linear.requires_grad_(False)
        self.projection_dim = linear.out_features // 3
        self.adapters = nn.ModuleDict({
            name: PEGOGroup(linear.in_features, self.projection_dim, r, groups)
            for name in ('q', 'k', 'v')})

    def forward(self, x):
        return self.linear(x) + torch.cat([self.adapters[name](x)
                                          for name in ('q', 'k', 'v')], dim=-1)

    def projection_groups(self):
        for index, name in enumerate(('q', 'k', 'v')):
            start = index * self.projection_dim
            yield self.linear.weight[start:start + self.projection_dim], self.adapters[name]


def inject_pego(visual, text_transformer, r=4, groups=4):
    visual.requires_grad_(False)
    text_transformer.requires_grad_(False)
    for block in visual.trunk.blocks:
        block.attn.qkv = PEGOQKVLinear(block.attn.qkv, r, groups)
    for layer in text_transformer.encoder.layer:
        attention = layer.attention.self
        for name in ('query', 'key', 'value'):
            setattr(attention, name, PEGOLinear(getattr(attention, name), r, groups))
    return visual, text_transformer


def pego_penalties(model, recompute=True):
    """Sum across all towers/layers/QKV, never across unrelated projections."""
    preserve, diversify = [], []
    for module in model.modules():
        if isinstance(module, (PEGOLinear, PEGOQKVLinear)):
            for weight, group in module.projection_groups():
                p, d = group.penalties(weight, recompute=recompute)
                preserve.append(p)
                diversify.append(d)
    if not preserve:
        raise ValueError('model has no PEGO projections')
    return torch.stack(preserve).sum(), torch.stack(diversify).sum()
