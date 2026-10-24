"""Independent Q/K/V factors on native timm, BERT and OpenAI CLIP attention.

Weight parametrizations retain the native attention forward/masks/pooling.
Only the low-rank factors train; original weights and biases stay frozen.
"""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from network.common.pego import _orthogonal_penalties


class Factors(nn.Module):
    def __init__(self, initial_a, out_features):
        super().__init__()
        self.lora_A = nn.Parameter(initial_a.clone())
        self.lora_B = nn.Parameter(initial_a.new_zeros(out_features, initial_a.shape[0]))

    def delta(self):
        return self.lora_B @ self.lora_A


class ProjectionResidual(nn.Module):
    def __init__(self, in_features, out_features, groups, generator):
        super().__init__()
        if groups not in (1, 4):
            raise ValueError('Unified CLIP uses one rank16 group or four rank4 groups')
        initial = torch.empty(16, in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(initial, a=math.sqrt(5), generator=generator)
        self.groups = nn.ModuleList(Factors(a, out_features) for a in initial.chunk(groups, dim=0))

    def delta(self):
        return sum(group.delta() for group in self.groups)  # unit scale; no group averaging

    def penalties(self, weight, recompute=True):
        factors = (*(g.lora_A for g in self.groups), *(g.lora_B for g in self.groups))
        if recompute and torch.is_grad_enabled() and any(p.requires_grad for p in factors):
            # Recompute one projection's dense L1 intermediates during backward.
            # The exact objective and its gradients are unchanged.
            return checkpoint(_orthogonal_penalties, weight, *factors,
                              use_reentrant=False, preserve_rng_state=False)
        return _orthogonal_penalties(weight, *factors)


class WeightResidual(nn.Module):
    def __init__(self, shape, fused, groups, generator):
        super().__init__()
        outputs, inputs = shape
        self.fused = fused
        if fused and outputs % 3:
            raise ValueError('A fused QKV projection must have three equal output slices')
        count = 3 if fused else 1
        self.projections = nn.ModuleList(ProjectionResidual(inputs, outputs//count, groups, generator)
                                         for _ in range(count))

    def forward(self, original):
        delta = torch.cat([p.delta() for p in self.projections], dim=0)
        return original + delta


def inject_qkv(backbone, backbone_name, method, seed=0):
    """Return a non-Module registry of the 72 projections for statistics/PEGO."""
    if method not in ('fedavglora', 'fedsalora', 'fedpego'):
        raise ValueError('QKV injection requires a LoRA method')
    backbone.requires_grad_(False)
    groups = 4 if method == 'fedpego' else 1
    generator = torch.Generator().manual_seed(seed)
    entries = []

    def add(owner, attribute, label, fused):
        original = getattr(owner, attribute)
        if original.ndim != 2 or parametrize.is_parametrized(owner, attribute):
            raise ValueError('Expected an unmodified original projection matrix')
        residual = WeightResidual(original.shape, fused, groups, generator)
        parametrize.register_parametrization(owner, attribute, residual)
        for index, part in enumerate(residual.projections):
            entries.append({'label': label + ('.'+('q','k','v')[index] if fused else ''),
                            'owner': owner, 'attribute': attribute, 'index': index,
                            'fused': fused, 'residual': part})

    if backbone_name == 'biomedclip':
        visual = backbone.visual.trunk.blocks
        text = backbone.text.transformer.encoder.layer
        if len(visual) != 12 or len(text) != 12:
            raise ValueError('BiomedCLIP requires 12 vision and 12 text blocks')
        for i, block in enumerate(visual):
            add(block.attn.qkv, 'weight', f'vision.{i}', True)
        for i, block in enumerate(text):
            for short, name in zip(('q','k','v'), ('query','key','value')):
                add(getattr(block.attention.self, name), 'weight', f'text.{i}.{short}', False)
    elif backbone_name == 'openai_clip':
        for tower, blocks in (('vision', backbone.visual.transformer.resblocks),
                               ('text', backbone.transformer.resblocks)):
            if len(blocks) != 12:
                raise ValueError('OpenAI CLIP ViT-B/16 requires 12 blocks per tower')
            for i, block in enumerate(blocks):
                if not isinstance(block.attn, nn.MultiheadAttention):
                    raise ValueError('Expected native OpenAI MultiheadAttention')
                add(block.attn, 'in_proj_weight', f'{tower}.{i}', True)
    else:
        raise ValueError('Unsupported CLIP backbone')
    if len(entries) != 72 or len({e['label'] for e in entries}) != 72:
        raise ValueError('Expected exactly 72 unique Q/K/V target projections')
    factors = {id(p) for e in entries for group in e['residual'].groups for p in group.parameters()}
    if factors != {id(p) for p in backbone.parameters() if p.requires_grad}:
        raise ValueError('Only the independent LoRA A/B factors may be trainable')
    return entries


def lora_layout(entries):
    """Serializable inventory of actual factors, including asymmetric tower widths."""
    projections = []
    towers = {tower: {'targets': 0, 'A_parameters': 0, 'B_parameters': 0} for tower in ('vision', 'text')}
    for entry in entries:
        groups = entry['residual'].groups
        ranks = [group.lora_A.shape[0] for group in groups]
        inputs = groups[0].lora_A.shape[1]
        outputs = groups[0].lora_B.shape[0]
        if sum(ranks) != 16 or any(tuple(g.lora_A.shape) != (rank, inputs)
                                  or tuple(g.lora_B.shape) != (outputs, rank)
                                  for g, rank in zip(groups, ranks)):
            raise ValueError('Invalid independent rank-16 LoRA budget')
        a = sum(g.lora_A.numel() for g in groups)
        b = sum(g.lora_B.numel() for g in groups)
        tower = entry['label'].split('.')[0]
        towers[tower]['targets'] += 1
        towers[tower]['A_parameters'] += a
        towers[tower]['B_parameters'] += b
        projections.append({'target': entry['label'], 'in_features': inputs, 'out_features': outputs,
                            'group_ranks': ranks, 'scale_per_group': 1., 'A_parameters': a, 'B_parameters': b})
    return {'targets': len(entries), 'rank_per_projection': 16,
            'factor_tensors': sum(2 * len(e['residual'].groups) for e in entries),
            'trainable_parameters': sum(t['A_parameters'] + t['B_parameters'] for t in towers.values()),
            'towers': towers, 'projections': projections}


def pego_penalties(entries, recompute=True):
    if not entries:
        raise ValueError('No PEGO targets')
    preserve = diversify = None
    for entry in entries:
        original = getattr(entry['owner'].parametrizations, entry['attribute']).original
        weight = original.chunk(3, dim=0)[entry['index']] if entry['fused'] else original
        p, d = entry['residual'].penalties(weight, recompute=recompute)
        preserve = p if preserve is None else preserve+p
        diversify = d if diversify is None else diversify+d
    return preserve, diversify
