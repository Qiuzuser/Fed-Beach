"""FedSDAF-LLaVA: source GELU dual adapters with causal answer distillation.

This is an explicit LLaVA adaptation, not the released ViT classifier. See
docs/VLM_FedSDAF.md for paper/source differences and corrected federation.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F


def is_shared(key):
    return 'mm_projector' in key or '.sdaf_invariant.' in key or '.sdaf_norm.' in key


def is_private(key):
    return '.sdaf_aware.' in key or '.sdaf_private_norm.' in key


class SDAFAdapter(nn.Module):
    def __init__(self, hidden, width, dtype=None, device=None):
        super().__init__()
        if width < 1:
            raise ValueError('FedSDAF adapter width must be positive')
        # Source uses ordinary nn.Linear initialization, including both biases.
        self.down = nn.Linear(hidden, width, dtype=dtype, device=device)
        self.up = nn.Linear(width, hidden, dtype=dtype, device=device)

    def forward(self, h):
        return self.up(F.gelu(self.down(h)))


class SDAFMLP(nn.Module):
    def __init__(self, mlp, hidden, width):
        super().__init__()
        self.mlp = mlp.requires_grad_(False)
        base = next(mlp.parameters())
        kw = dict(dtype=base.dtype, device=base.device)
        self.sdaf_invariant = SDAFAdapter(hidden, width, **kw)
        self.sdaf_aware = SDAFAdapter(hidden, width, **kw)
        self.sdaf_norm = nn.LayerNorm(hidden, **kw)
        self.sdaf_private_norm = nn.LayerNorm(hidden, **kw)
        self.sdaf_hat = copy.deepcopy(self.sdaf_invariant).requires_grad_(False)
        self.phase = 'global'

    def forward(self, x):
        h = self.mlp(x)
        if self.phase == 'global':
            return self.sdaf_norm(h + self.sdaf_invariant(h))
        if self.phase not in ('dual', 'personal'):
            raise ValueError(f'Invalid FedSDAF phase: {self.phase}')
        invariant = self.sdaf_hat if self.phase == 'dual' else self.sdaf_invariant
        return self.sdaf_private_norm(h + .5 * invariant(h) + .5 * self.sdaf_aware(h))


def inject_fedsdaf(model, width):
    for layer in model.layers:
        layer.mlp = SDAFMLP(layer.mlp, model.config.hidden_size, width)


def set_phase(model, phase, train=False):
    if phase not in ('global', 'dual', 'personal'):
        raise ValueError(f'Invalid FedSDAF phase: {phase}')
    for layer in model.layers:
        block = layer.mlp
        block.phase = phase
        if train:
            block.sdaf_invariant.requires_grad_(phase == 'global')
            block.sdaf_norm.requires_grad_(phase == 'global')
            block.sdaf_aware.requires_grad_(phase == 'dual')
            block.sdaf_private_norm.requires_grad_(phase == 'dual')
            block.sdaf_hat.requires_grad_(False)
    if train:
        # One full, federated projector; update it in the shared phase only.
        # The private phase uses its latest weights, without a private copy.
        model.mm_projector.requires_grad_(phase == 'global')


@torch.no_grad()
def start_round(model):
    for layer in model.layers:
        block = layer.mlp
        block.sdaf_hat.load_state_dict(block.sdaf_invariant.state_dict())
        block.sdaf_private_norm.load_state_dict(block.sdaf_norm.state_dict())


def restore_trainability(model):
    for name, p in model.named_parameters():
        p.requires_grad_(is_shared(name) or is_private(name))
    set_phase(model, 'global')


def stage_objective(student, targets, teacher):
    """Official CE + KL(teacher.detach || student), coefficient=T=1.

    Inputs contain ONLY causally shifted supervised answer positions. Padding,
    image and question positions never contribute to CE or distillation.
    """
    ce = F.cross_entropy(student.float(), targets)
    kd = F.kl_div(F.log_softmax(student.float(), dim=-1),
                  F.softmax(teacher.detach().float(), dim=-1), reduction='batchmean')
    return ce + kd, ce, kd
