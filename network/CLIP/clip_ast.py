"""Dual-tower CLIP-AST on BiomedCLIP (CVPR 2025, uyzhang/CLIP-AST).

Only original Transformer parameters are candidates. Splitting timm's packed
QKV preserves its pretrained function and parameter count, while allowing the
six Q/K/V tensors to be selected independently as in the released CLIP code.
"""
from collections import OrderedDict

import open_clip
import torch
from torch import nn
import torch.nn.functional as F

from network.CLIP.models import BIOMEDCLIP_MODEL, _BiomedCLIPDynamicTextClassifier
from util.clip.protocol import TEMPLATE


class SeparateQKV(nn.Module):
    def __init__(self, linear):
        super().__init__()
        if not isinstance(linear, nn.Linear) or linear.out_features != 3 * linear.in_features or linear.bias is None:
            raise ValueError('CLIP-AST expects a biased packed QKV projection')
        for label, weight in zip(('q', 'k', 'v'), linear.weight.chunk(3)):
            self.register_parameter(label + '_proj_weight', nn.Parameter(weight.detach().clone()))
        for label, bias in zip(('q', 'k', 'v'), linear.bias.chunk(3)):
            self.register_parameter(label + '_proj_bias', nn.Parameter(bias.detach().clone()))

    def forward(self, x):
        weight = torch.cat([getattr(self, s + '_proj_weight') for s in ('q', 'k', 'v')])
        bias = torch.cat([getattr(self, s + '_proj_bias') for s in ('q', 'k', 'v')])
        return F.linear(x, weight, bias)


class BiomedCLIPASTClassifier(_BiomedCLIPDynamicTextClassifier):
    def __init__(self, num_classes=8, label_names=None):
        super().__init__()
        if label_names is None:
            from datautil.clip.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        if len(label_names) != num_classes:
            raise ValueError('class names must match num_classes')
        backbone, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in backbone.parameters())
        for block in backbone.visual.trunk.blocks:
            block.attn.qkv = SeparateQKV(block.attn.qkv)
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        tokens = tokenizer([TEMPLATE.format(class_name=name) for name in label_names])
        self._init_clip(backbone, tokens, train_backbone=False, train_logit_scale=False)
        self.ast_blocks = self._candidate_blocks()
        self.select_parameters([])

    def _candidate_blocks(self):
        groups = OrderedDict()
        visual = (
            'attn.qkv.q_proj_weight', 'attn.qkv.k_proj_weight', 'attn.qkv.v_proj_weight',
            'attn.qkv.q_proj_bias', 'attn.qkv.k_proj_bias', 'attn.qkv.v_proj_bias',
            'attn.proj.weight', 'attn.proj.bias', 'norm1.weight', 'norm1.bias',
            'mlp.fc1.weight', 'mlp.fc1.bias', 'mlp.fc2.weight', 'mlp.fc2.bias',
            'norm2.weight', 'norm2.bias',
        )
        text = (
            'attention.self.query.weight', 'attention.self.key.weight', 'attention.self.value.weight',
            'attention.self.query.bias', 'attention.self.key.bias', 'attention.self.value.bias',
            'attention.output.dense.weight', 'attention.output.dense.bias',
            'attention.output.LayerNorm.weight', 'attention.output.LayerNorm.bias',
            'intermediate.dense.weight', 'intermediate.dense.bias',
            'output.dense.weight', 'output.dense.bias',
            'output.LayerNorm.weight', 'output.LayerNorm.bias',
        )
        # Match the released OpenAI block traversal order for score ties, despite
        # timm/BERT registering their modules in a different order.
        all_names = dict(self.named_parameters())
        for root, blocks, suffixes in (
                ('visual.trunk.blocks', self.visual.trunk.blocks, visual),
                ('text_transformer.encoder.layer', self.text_transformer.encoder.layer, text)):
            for index in range(len(blocks)):
                prefix = f'{root}.{index}.'
                expected = {prefix + s for s in suffixes}
                actual = {name for name in all_names if name.startswith(prefix)}
                if actual != expected:
                    raise ValueError(f'unsupported CLIP-AST block {prefix}: missing={expected - actual}, extra={actual - expected}')
                groups[prefix[:-1]] = [prefix + suffix for suffix in suffixes]
        return groups

    @property
    def candidate_names(self):
        return [name for names in self.ast_blocks.values() for name in names]

    def select_parameters(self, names):
        names = set(names)
        if not names.issubset(self.candidate_names):
            raise ValueError('CLIP-AST can only select original parameters inside both towers\' Transformer blocks')
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name in names)
            parameter.grad = None

    def normalized_features(self, images):
        # Keep normalization and SCL numerics in FP32 under BF16 autocast.
        return (F.normalize(self._image_features(images).float(), dim=-1),
                F.normalize(self._encode_class_text().float(), dim=-1))

    def forward(self, images):
        image, text = self.normalized_features(images)
        return 100. * image @ text.t()


def ast_objective(image, text, reference_image, reference_text, labels,
                  image_weight=1., text_weight=1., logit_weight=1.):
    """Released ce_scl objective; KL is divided by B*C, not B."""
    logits = 100. * image.float() @ text.float().t()
    reference_logits = 100. * reference_image.float() @ reference_text.float().t()
    terms = {
        'classification_loss': F.cross_entropy(logits, labels),
        'image_consistency_loss': F.l1_loss(image.float(), reference_image.float()),
        'text_consistency_loss': F.l1_loss(text.float(), reference_text.float()),
        'logit_consistency_loss': F.kl_div(
            F.log_softmax(logits, dim=1), F.log_softmax(reference_logits, dim=1),
            reduction='sum', log_target=True) / logits.numel(),
    }
    loss = (terms['classification_loss'] + image_weight * terms['image_consistency_loss']
            + text_weight * terms['text_consistency_loss'] + logit_weight * terms['logit_consistency_loss'])
    return loss, logits, terms


def adaptive_scores(model, optimizer, eps=1e-4):
    """Official mean(1 / (sqrt(v) + eps)); deliberately no bias correction."""
    params = dict(model.named_parameters())
    scores = OrderedDict()
    for name in model.candidate_names:
        state = optimizer.state.get(params[name], {})
        if 'exp_avg_sq' not in state:
            raise ValueError(f'no AdamW second moment for candidate {name}')
        score = (1. / (state['exp_avg_sq'].float().sqrt() + eps)).mean().item()
        if not torch.isfinite(torch.tensor(score)):
            raise ValueError(f'non-finite selection score: {name}')
        scores[name] = score
    return scores


def select_top_parameters(blocks, scores, top_k):
    if set(scores) != {name for names in blocks.values() for name in names}:
        raise ValueError('selection scores must cover all dual-tower candidates')
    selected = []
    for names in blocks.values():
        if not 1 <= top_k <= len(names):
            raise ValueError('top_k must fit every Transformer block')
        selected.extend(sorted(names, key=lambda name: scores[name])[-top_k:])
    return sorted(selected)
