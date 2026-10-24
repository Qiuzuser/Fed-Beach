"""FedSPU neuron masks for the unmodified SAM ViT-B computation graph.

Residual-channel identities are tied across the encoder's residual stream.
Each block independently samples FFN hidden neurons and attention head
coordinates. Q/K/V share those head coordinates (also shared by relative
position vectors); weights are active only at active input/output endpoints.
These structural ties adapt the original CNN neuron rule to SAM attention.
"""
import hashlib
import math

import torch

from network.SAM.sam_selective import configure_late_ft

MASK_VERSION = 'sam_fedspu_neuron_endpoints_v1'


def configure_fedspu(model):
    # All blocks are candidates; the optimizer selects coordinates within them.
    return configure_late_ft(model, last_k=12)


class SAMNeuronSelector:
    def __init__(self, model, target_fraction=.5):
        if not math.isfinite(target_fraction) or not 0 < target_fraction <= 1:
            raise ValueError('spu_target_fraction must be in (0, 1]')
        blocks = model.image_encoder.blocks
        if len(blocks) != 12:
            raise ValueError('FedSPU-SAM requires a 12-block encoder')
        self.dim = blocks[0].norm1.normalized_shape[0]
        self.info = []
        for block in blocks:
            if block.norm1.normalized_shape[0] != self.dim:
                raise ValueError('Residual channel dimensions must agree across blocks')
            heads = block.attn.num_heads
            self.info.append({'heads': heads, 'head_dim': self.dim // heads,
                              'hidden': block.mlp.lin1.out_features})
        self.shapes = {n: tuple(p.shape) for n, p in model.named_parameters()
                       if n.startswith('image_encoder.blocks.')}
        self.candidate_count = sum(math.prod(s) for s in self.shapes.values())
        self.always_names = [n for n, p in model.named_parameters()
                             if p.requires_grad and n not in self.shapes]
        self.always_count = sum(p.numel() for n, p in model.named_parameters() if n in self.always_names)
        self.target_fraction = target_fraction
        # Exhaust all shape-induced breakpoints; no data or validation search.
        sizes = {self.dim, *(i['head_dim'] for i in self.info), *(i['hidden'] for i in self.info)}
        rates = {k / size for size in sizes for k in range(1, size + 1)}
        target = self.candidate_count * target_fraction
        self.rate = min(rates, key=lambda r: (abs(self.count_for_rate(r) - target), r))
        self.active_count = self.count_for_rate(self.rate)

    @staticmethod
    def _number(size, rate):
        return max(1, min(size, math.floor(size * rate + 1e-10)))

    def _counts(self, rate):
        residual = self._number(self.dim, rate)
        counts = {}
        for i, info in enumerate(self.info):
            head = self._number(info['head_dim'], rate)
            attention, hidden = head * info['heads'], self._number(info['hidden'], rate)
            prefix = f'image_encoder.blocks.{i}.'
            local = {'attn.qkv.weight': 3 * attention * residual, 'attn.qkv.bias': 3 * attention,
                     'attn.proj.weight': residual * attention, 'attn.proj.bias': residual,
                     'mlp.lin1.weight': hidden * residual, 'mlp.lin1.bias': hidden,
                     'mlp.lin2.weight': residual * hidden, 'mlp.lin2.bias': residual,
                     'norm1.weight': residual, 'norm1.bias': residual,
                     'norm2.weight': residual, 'norm2.bias': residual}
            for name in ('attn.rel_pos_h', 'attn.rel_pos_w'):
                full_name = prefix + name
                if full_name in self.shapes:
                    local[name] = self.shapes[full_name][0] * head
            counts.update({prefix + n: v for n, v in local.items() if prefix + n in self.shapes})
        if set(counts) != set(self.shapes):
            raise ValueError('Unsupported SAM block parameters in FedSPU candidate scope')
        return counts

    def count_for_rate(self, rate):
        return sum(self._counts(rate).values())

    def sample(self, generator):
        def draw(n):
            return torch.randperm(n, generator=generator)[:self._number(n, self.rate)].sort().values
        return {'residual': draw(self.dim),
                'blocks': [{'head': draw(i['head_dim']), 'hidden': draw(i['hidden'])} for i in self.info]}

    def validate(self, selection):
        if set(selection) != {'residual', 'blocks'} or len(selection['blocks']) != len(self.info):
            raise ValueError('Invalid FedSPU neuron selection layout')
        pairs = [(selection['residual'], self.dim)]
        for group, info in zip(selection['blocks'], self.info):
            if set(group) != {'head', 'hidden'}:
                raise ValueError('Invalid FedSPU block selection')
            pairs.extend([(group['head'], info['head_dim']), (group['hidden'], info['hidden'])])
        for values, size in pairs:
            if (values.dtype != torch.int64 or values.ndim != 1
                    or len(values) != self._number(size, self.rate)
                    or values.min() < 0 or values.max() >= size
                    or not torch.equal(values, values.unique(sorted=True))):
                raise ValueError('Invalid FedSPU selected neuron indices')

    def masks(self, selection, device='cpu'):
        def vector(size, selected):
            out = torch.zeros(size, dtype=torch.bool, device=device)
            out[selected.to(device)] = True
            return out
        r = vector(self.dim, selection['residual'])
        masks = {}
        for i, (group, info) in enumerate(zip(selection['blocks'], self.info)):
            a = vector(info['head_dim'], group['head'])
            attention = a.repeat(info['heads'])
            qkv = attention.repeat(3)
            h = vector(info['hidden'], group['hidden'])
            prefix = f'image_encoder.blocks.{i}.'
            local = {'attn.qkv.weight': qkv[:, None] & r[None, :], 'attn.qkv.bias': qkv,
                     'attn.proj.weight': r[:, None] & attention[None, :], 'attn.proj.bias': r,
                     'mlp.lin1.weight': h[:, None] & r[None, :], 'mlp.lin1.bias': h,
                     'mlp.lin2.weight': r[:, None] & h[None, :], 'mlp.lin2.bias': r,
                     'norm1.weight': r, 'norm1.bias': r, 'norm2.weight': r, 'norm2.bias': r}
            for name in ('attn.rel_pos_h', 'attn.rel_pos_w'):
                if prefix + name in self.shapes:
                    local[name] = a[None, :].expand(self.shapes[prefix + name])
            masks.update({prefix + n: mask for n, mask in local.items() if prefix + n in self.shapes})
        return masks

    @staticmethod
    def index_tensors(selection):
        return [selection['residual'], *(t for b in selection['blocks'] for t in (b['head'], b['hidden']))]

    def index_bytes(self, selection):
        return sum(t.numel() * t.element_size() for t in self.index_tensors(selection))

    def digest(self, selection):
        digest = hashlib.sha256()
        for tensor in self.index_tensors(selection):
            digest.update(tensor.cpu().numpy().tobytes())
        return digest.hexdigest()

    def contract(self):
        return {'version': MASK_VERSION, 'target_fraction': self.target_fraction,
                'neuron_fraction': self.rate, 'active_encoder': self.active_count,
                'candidate_encoder': self.candidate_count, 'always_active': self.always_count,
                'shapes': self.shapes, 'always_names': self.always_names}
