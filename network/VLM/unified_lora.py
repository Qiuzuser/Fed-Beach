"""FP32 master factors on all seven native Mistral projections, including GQA."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from network.VLM.pego_vlm import _projection_penalties

TARGETS = {'self_attn': ('q_proj','k_proj','v_proj','o_proj'), 'mlp': ('gate_proj','up_proj','down_proj')}


class Factors(nn.Module):
    def __init__(self, initial, outputs):
        super().__init__()
        self.lora_A = nn.Parameter(initial.clone())
        self.lora_B = nn.Parameter(initial.new_zeros(outputs, initial.shape[0]))


class UnifiedLoRALinear(nn.Module):
    def __init__(self, linear, groups, generator):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        a = torch.empty(16, linear.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.groups = nn.ModuleList(Factors(chunk, linear.out_features) for chunk in a.chunk(groups))
        self.groups.to(device=linear.weight.device)
    def forward(self, x):
        # BF16 autocast supplies compute views; stored parameters and their grads remain FP32.
        return self.linear(x) + sum((x @ g.lora_A.T) @ g.lora_B.T for g in self.groups)
    def penalties(self, chunk_rows):
        factors = (*(g.lora_A for g in self.groups), *(g.lora_B for g in self.groups))
        return checkpoint(_projection_penalties, self.linear.weight, chunk_rows, *factors,
                          use_reentrant=False, preserve_rng_state=False)


def inject(mistral, method, seed, expected_layers=32):
    if method not in ('fedavglora_vlm','fedsalora_vlm','fedpego_vlm'):
        raise ValueError('Unsupported unified LoRA method')
    if len(mistral.layers) != expected_layers: raise ValueError('Unexpected Mistral layer count')
    for layer in mistral.layers:
        for parent,names in TARGETS.items():
            for name in names:
                if not isinstance(getattr(getattr(layer,parent),name),nn.Linear):
                    raise TypeError('Expected original Linear projections; injection cannot be repeated')
    generator = torch.Generator().manual_seed(seed)
    groups = 4 if method == 'fedpego_vlm' else 1
    layout = []
    for index, layer in enumerate(mistral.layers):
        for parent, names in TARGETS.items():
            owner = getattr(layer, parent)
            for name in names:
                linear = getattr(owner, name)
                if not isinstance(linear, nn.Linear): raise TypeError('Expected native Linear projections')
                setattr(owner, name, UnifiedLoRALinear(linear, groups, generator))
                layout.append({'target': f'layers.{index}.{parent}.{name}',
                    'input': linear.in_features, 'output': linear.out_features,
                    'ranks': [16//groups]*groups, 'scale': 1.})
    return layout
