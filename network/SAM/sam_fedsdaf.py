"""FedSDAF-SAM: dual adapters at the common 24 encoder + 6 decoder sites.

Knowledge interaction stays in the private domain-aware branch. The v2 SAM
adaptation reuses its bottleneck projections: z = D_down(h), attends over
[GELU(z), z] at EACH spatial position, then applies D_up to the first output.
The 24 encoder / 6 decoder interactions therefore use 192 / 64 channels.
This explicit lightweight adaptation preserves spatial alignment and never
mixes images; it is not the paper's original full-width interaction formula.
"""
import torch
from torch import nn

from network.SAM.sam_adapter import BottleneckAdapter, inject_sam_adapter


class AwareInteraction(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        if dim % heads:
            raise ValueError('KIA dimension must be divisible by its attention heads')
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)

    def forward(self, delta, context):
        shape = context.shape
        tokens = self.norm(torch.stack((delta, context), dim=-2)).reshape(-1, 2, shape[-1])
        mixed, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return mixed[:, 0].reshape(shape)


class KnowledgeIntegratorAdapter(nn.Module):
    def __init__(self, invariant, ratio=.25, heads=8):
        super().__init__()
        self.skip_connect = invariant.skip_connect
        invariant.skip_connect = False
        self.invariant = invariant
        dim = invariant.D_fc1.in_features
        self.aware = BottleneckAdapter(dim, ratio, skip_connect=False)
        self.interaction_dim = self.aware.D_fc1.out_features
        self.aware_interaction = AwareInteraction(self.interaction_dim, heads)
        self.mode = 'global'

    def forward(self, x):
        shared = self.invariant(x)
        if self.mode == 'global':
            delta = shared  # Official single-adapter inference uses scale=1.
        elif self.mode == 'personal':
            # Both feature tokens use the existing private down-projection.
            # Interact before lifting back to the residual's original width;
            # no new compression/reconstruction matrices are introduced.
            context = self.aware.D_fc1(x)
            mixed = self.aware_interaction(self.aware.act(context), context)
            private = self.aware.D_fc2(mixed)
            delta = .5 * (shared + private)  # Paper Eq. (2).
        else:
            raise ValueError(f'Unknown FedSDAF branch: {self.mode}')
        # MLP-parallel slots return only a delta; their outer scale=.5 remains
        # in the common SAM wrapper. Never add the outer residual a second time.
        return x + delta if self.skip_connect else delta


def kia_modules(model):
    return [m for m in model.modules() if isinstance(m, KnowledgeIntegratorAdapter)]


def set_fedsdaf_mode(model, mode):
    if mode not in ('global', 'personal'):
        raise ValueError('FedSDAF mode must be global or personal')
    for module in kia_modules(model):
        module.mode = mode


def fedsdaf_parameter_groups(model):
    shared, private = {}, {}
    for name, module in model.named_modules():
        if not isinstance(module, KnowledgeIntegratorAdapter):
            continue
        shared.update((f'{name}.invariant.{n}', p) for n, p in module.invariant.named_parameters())
        for branch in ('aware', 'aware_interaction'):
            private.update((f'{name}.{branch}.{n}', p)
                           for n, p in getattr(module, branch).named_parameters())
    if not shared or not private:
        raise ValueError('FedSDAF requires both invariant and aware adapter parameters')
    return shared, private


def inject_sam_fedsdaf(model, ratio=.25, scale=.5, heads=8):
    if getattr(model, 'output_mode', None) != 'mask0':
        raise ValueError('FedSDAF-SAM requires native mask0 without a task head')
    # Reuse the tested SAM residual/window/positional paths and pair the shared
    # bottleneck initialization with the ordinary FedAvg-Adapter baseline.
    model = inject_sam_adapter(model, ratio, scale)
    slots = [(block, attr) for block in model.image_encoder.blocks
             for attr in ('attn_adapter', 'mlp_adapter')]
    slots += [(block, attr) for block in model.mask_decoder.transformer.layers
              for attr in ('token_adapter', 'mlp_adapter', 'image_adapter')]
    for block, attr in slots:
        setattr(block, attr, KnowledgeIntegratorAdapter(getattr(block, attr), ratio, heads))
    return model
