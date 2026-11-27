"""Vision-only Selective models with 16 original parameter tensors per block."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from network.CLIP.fedspu import FedSPUCLIP
from network.CLIP.unified_classifier import dual_classification_loss


class IndependentQKV(nn.Module):
    """Re-express a packed original tensor without changing values or capacity."""
    def forward(self, q, k, v):
        return torch.cat((q, k, v), dim=0)

    def right_inverse(self, packed):
        if packed.shape[0] % 3:
            raise ValueError('Expected three equally sized original Q/K/V projections')
        return tuple(value.detach().clone() for value in packed.chunk(3, dim=0))


class UnifiedSelectiveCLIP(FedSPUCLIP):
    def __init__(self, backbone, tokenizer, args):
        super().__init__(backbone, tokenizer, args)
        self.method = args.alg
        # The immutable teacher needs only the visual tower and cached class text.
        self.teacher_visual = (copy.deepcopy(backbone.visual).requires_grad_(False).eval()
                               if self.method == 'clipast' else None)
        self.independent_qkv = True
        self.candidate_blocks = {}
        for index, block in enumerate(self.vision_blocks):
            if self.block_kind == 'timm':
                owner, root, attributes = block.attn.qkv, 'attn.qkv.', ('weight', 'bias')
                suffixes = ('attn.proj.weight', 'attn.proj.bias', 'norm1.weight', 'norm1.bias',
                            'mlp.fc1.weight', 'mlp.fc1.bias', 'mlp.fc2.weight', 'mlp.fc2.bias',
                            'norm2.weight', 'norm2.bias')
            else:
                owner, root, attributes = block.attn, 'attn.', ('in_proj_weight', 'in_proj_bias')
                suffixes = ('attn.out_proj.weight', 'attn.out_proj.bias', 'ln_1.weight', 'ln_1.bias',
                            'mlp.c_fc.weight', 'mlp.c_fc.bias', 'mlp.c_proj.weight', 'mlp.c_proj.bias',
                            'ln_2.weight', 'ln_2.bias')
            qkv_names = []
            for attribute in attributes:
                if getattr(owner, attribute) is None:
                    raise ValueError('Selective benchmark requires biased Q/K/V projections')
                parametrize.register_parametrization(owner, attribute, IndependentQKV())
                qkv_names.extend(f'{root}parametrizations.{attribute}.original{i}' for i in range(3))
            prefix = f'{self.candidate_prefix}{index}.'
            names = [prefix + name for name in (*qkv_names, *suffixes)]
            actual = {n for n, _ in self.named_parameters() if n.startswith(prefix)}
            if actual != set(names) or len(names) != 16:
                raise ValueError(f'Unsupported Selective block layout: {prefix}')
            self.candidate_blocks[index] = names
        self.candidate_names = tuple(n for group in self.candidate_blocks.values() for n in group)
        if self.class_tokens.shape != (self.num_classes, 256 if args.backbone == 'biomedclip' else 77):
            raise ValueError('Selective requires all dataset classes and native token context length')
        self.select_parameters(self.candidate_names)
        self.train(False)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.backbone.eval()
        if getattr(self, 'teacher_visual', None) is not None:
            self.teacher_visual.eval()
        return self

    def select_parameters(self, names):
        names = set(names)
        if not names.issubset(self.candidate_names):
            raise ValueError('Only original vision-block parameters may be selected')
        if self.classifier_head is not None:
            names.update(('classifier_head.weight','classifier_head.bias'))
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name in names)
            parameter.grad = None

    def image_features(self, images):
        if images.dtype != torch.float32:
            raise ValueError('Selective CLIP requires FP32 images')
        with parametrize.cached():
            return self.backbone.encode_image(images, normalize=True)

    def forward(self, images, return_branches=False):
        image = self.image_features(images)
        logits = self.backbone.logit_scale.exp() * image @ self.text_features.T
        return self.classification_output(logits, image, return_branches)

    def training_objective(self, images, labels, args=None):
        image = self.image_features(images)
        logits = self.backbone.logit_scale.exp() * image @ self.text_features.T
        if self.classifier_head is not None:
            return dual_classification_loss(logits, self.classifier_head(image), labels)
        ce = F.cross_entropy(logits, labels, weight=None, reduction='mean', label_smoothing=0.)
        image_loss = logit_loss = ce.new_zeros(())
        if self.teacher_visual is not None:
            with torch.no_grad():
                reference = F.normalize(self.teacher_visual(images).float(), dim=-1)
                reference_logits = self.backbone.logit_scale.exp() * reference @ self.text_features.T
            image_loss = F.l1_loss(image.float(), reference)
            # Preserve CLIP-AST's teacher-to-student KL divided by B*C.
            logit_loss = F.kl_div(F.log_softmax(logits.float(), dim=-1),
                                 F.log_softmax(reference_logits, dim=-1),
                                 reduction='sum', log_target=True) / logits.numel()
        loss = ce + image_loss + logit_loss
        return loss, {'classification': ce, 'image_consistency': image_loss,
                      'text_consistency': ce.new_zeros(()), 'logit_consistency': logit_loss, 'total': loss}
