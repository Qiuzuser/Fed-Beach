"""GPS per-output-neuron top-K connections in the original SAM encoder.

Matches the supplied SAM/utils_/pruning.py rule within blocks: freeze norms
and positions, train linear biases, select top-K absolute signed accumulated
gradients in every linear-weight row. Patch embedding/neck and the original
prompt encoder are frozen by the shared SAM protocol; decoder/head are dense.
"""
import hashlib
import math

import torch

from network.SAM.sam_selective import configure_late_ft

GPS_SCOPE_VERSION = 'sam_gps_blocks_topk_v1'


def configure_gps(model):
    configure_late_ft(model, 12)
    for name, parameter in model.image_encoder.blocks.named_parameters():
        if 'norm' in name or 'pos' in name:
            parameter.requires_grad_(False)
    return model


class SAMGPSSelector:
    def __init__(self, model, k=1):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError('gps_k must be a positive integer')
        self.k = k
        self.candidate_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()
                                 if n.startswith('image_encoder.blocks.')}
        self.weight_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()
                              if n in self.candidate_shapes and p.requires_grad and n.endswith('.weight')}
        if len(model.image_encoder.blocks) != 12 or len(self.weight_shapes) != 48:
            raise ValueError('GPS requires four original linear weight matrices in each of 12 blocks')
        if any(len(s) != 2 or k > s[1] for s in self.weight_shapes.values()):
            raise ValueError('gps_k exceeds the number of input connections')
        self.bias_names = [n for n, p in model.named_parameters()
                           if n in self.candidate_shapes and p.requires_grad and n.endswith('.bias')]
        self.dense_names = [n for n, p in model.named_parameters()
                            if p.requires_grad and n not in self.weight_shapes]
        self.candidate_count = sum(math.prod(s) for s in self.candidate_shapes.values())
        self.selection_gradient_count = sum(math.prod(s) for s in self.weight_shapes.values())
        self.selected_weight_count = sum(s[0]*k for s in self.weight_shapes.values())
        self.bias_count = sum(p.numel() for n, p in model.named_parameters() if n in self.bias_names)
        self.dense_count = sum(p.numel() for n, p in model.named_parameters() if n in self.dense_names)
        self.decoder_count = self.dense_count - self.bias_count

    def select(self, gradients):
        if set(gradients) != set(self.weight_shapes):
            raise ValueError('GPS gradient statistic layout does not match encoder weights')
        indices, selected_scores, diagnostics = {}, {}, {}
        for name, shape in self.weight_shapes.items():
            gradient = gradients[name]
            if tuple(gradient.shape) != shape or not torch.isfinite(gradient).all():
                raise ValueError('GPS requires finite encoder gradient statistics')
            scores = gradient.abs()
            # Lower column index wins ties; then sort positions for canonical packing.
            columns = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :self.k]
            columns = columns.sort(dim=1).values.cpu()
            indices[name] = columns
            selected_scores[name] = scores.cpu().gather(1, columns).clone()
            diagnostics[name] = {'selected': columns.numel(), 'rows': shape[0],
                                 'zero_gradient_rows': int((scores.amax(dim=1) == 0).sum())}
        return indices, selected_scores, diagnostics

    def validate(self, indices):
        if set(indices) != set(self.weight_shapes):
            raise ValueError('GPS selection parameter names do not match')
        for name, cols in indices.items():
            rows, inputs = self.weight_shapes[name]
            if (cols.dtype != torch.int64 or tuple(cols.shape) != (rows, self.k)
                    or cols.min() < 0 or cols.max() >= inputs
                    or (self.k > 1 and not (cols[:, 1:] > cols[:, :-1]).all())):
                raise ValueError('Invalid GPS per-neuron connection indices')

    def flat_indices(self, indices, device='cpu'):
        return {n: (torch.arange(s[0], dtype=torch.int64)[:, None]*s[1]+indices[n]).flatten().to(device)
                for n, s in self.weight_shapes.items()}

    def digest(self, indices):
        digest = hashlib.sha256()
        for name in sorted(indices):
            digest.update(name.encode())
            digest.update(indices[name].cpu().numpy().tobytes())
        return digest.hexdigest()

    def contract(self):
        return {'version': GPS_SCOPE_VERSION, 'k': self.k, 'candidate_shapes': self.candidate_shapes,
                'weight_shapes': self.weight_shapes, 'bias_names': self.bias_names,
                'dense_names': self.dense_names, 'tie_break': 'lower_input_index'}
