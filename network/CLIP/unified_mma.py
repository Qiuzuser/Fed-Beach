"""Native pFedMMA parallel adapters with private projections and shared middles.

OpenAI/timm branches use the original block's first norm. PubMedBERT is
post-norm, so its branch consumes the already normalized block input directly.
Native attention, masks, positions, pooling and projections are never replaced.
"""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from network.CLIP.unified_classifier import SharedClassifierMixin, dual_classification_loss
from util.clip.protocol import spec_for, seed_for


class GradientScale(torch.autograd.Function):
    """The released pFedMMA GSL: identity forward, scaled backward."""
    @staticmethod
    def forward(ctx, value, scale):
        ctx.scale = scale
        return value

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.scale, None


class PrivateAdapter(nn.Module):
    def __init__(self, width, bottleneck):
        super().__init__()
        self.down = nn.Sequential(nn.Linear(width, bottleneck), nn.ReLU())
        self.up = nn.Linear(bottleneck, width)


class UnifiedMMACLIP(SharedClassifierMixin, nn.Module):
    def __init__(self, backbone, tokenizer, args):
        super().__init__()
        self.backbone = backbone.float().requires_grad_(False).eval()
        self.backbone_name = args.backbone
        self.method = args.alg
        self.reference_params = sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale = float(backbone.logit_scale.detach())
        self.scale = args.mma_scale
        vision, text = self.blocks()
        start, end, dim = args.mma_start, args.mma_end, args.mma_dim
        if not 1 <= start <= end <= min(len(vision), len(text)):
            raise ValueError('pFedMMA layers must be an inclusive range of native transformer blocks')
        if not math.isfinite(self.scale) or self.scale <= 0 or dim < 1:
            raise ValueError('pFedMMA requires a positive finite scale and bottleneck dimension')
        visual_width = self.input_width(vision[0], 'visual')
        text_width = self.input_width(text[0], 'text')
        if dim >= min(visual_width, text_width):
            raise ValueError('pFedMMA bottleneck must be smaller than both tower widths')
        self.layers = tuple(range(start, end+1))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_for(args.seed, 'clip_pfedmma_init'))
            self.text_adapters = nn.ModuleDict({str(i):PrivateAdapter(text_width, dim) for i in self.layers})
            self.visual_adapters = nn.ModuleDict({str(i):PrivateAdapter(visual_width, dim) for i in self.layers})
            # One registered middle per layer; both modalities use that very same module.
            self.shared_adapters = nn.ModuleDict({str(i):nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
                                                 for i in self.layers})
            for group in (self.text_adapters, self.visual_adapters, self.shared_adapters):
                for module in group.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                        nn.init.zeros_(module.bias)
        spec = spec_for(args)
        self.num_classes = len(spec['classes'])
        self.register_buffer('class_tokens', tokenizer([spec['template'].format(class_name=c)
                                                        for c in spec['class_names']]))
        expected = 256 if self.backbone_name == 'biomedclip' else 77
        if self.class_tokens.shape != (self.num_classes, expected):
            raise ValueError('pFedMMA requires every class and the native tokenizer context length')
        self.mma_summary = {
            'layers_one_based':list(self.layers), 'bottleneck':dim, 'residual_scale':self.scale,
            'visual_width':visual_width, 'text_width':text_width,
            'shared':'one_Linear_ReLU_middle_per_layer_used_by_both_modalities',
            'private':'modality_specific_Linear_ReLU_down_and_Linear_up_including_biases',
            'gradient_scaling':'GSL(input,alpha); alpha*adapter; GSL(output,1/alpha)',
            'vision_input':'native_first_pre_norm',
            'text_input':('already_normalized_BERT_block_input; no_extra_norm'
                          if self.backbone_name == 'biomedclip' else 'native_ln_1'),
            'placement':'parallel_from_block_input; add_after_native_block',
            'G_U':'temporary_train_sample_weighted_private_mean; never_broadcast_into_private_state',
            'shared_params':sum(p.numel() for p in self.shared_adapters.parameters()),
            'private_params':sum(p.numel() for group in (self.visual_adapters, self.text_adapters)
                                 for p in group.parameters()),
        }
        self.train(False)
        self.init_classifier(getattr(args, 'classifier_head', False), args.seed,
                             args.backbone, getattr(args, 'dataset', 'isic'))
        self.train(False)

    def blocks(self):
        if self.backbone_name == 'openai_clip':
            return self.backbone.visual.transformer.resblocks, self.backbone.transformer.resblocks
        if self.backbone_name == 'biomedclip':
            return self.backbone.visual.trunk.blocks, self.backbone.text.transformer.encoder.layer
        raise ValueError('Unsupported pFedMMA backbone')

    def input_width(self, block, tower):
        if self.backbone_name == 'openai_clip':
            return block.ln_1.normalized_shape[0]
        if tower == 'visual':
            return block.norm1.normalized_shape[0]
        return block.attention.self.query.in_features

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _hook(self, tower, layer):
        private = (self.visual_adapters if tower == 'visual' else self.text_adapters)[str(layer)]
        shared = self.shared_adapters[str(layer)]

        def inject(block, inputs, kwargs, output):
            x = inputs[0] if inputs else next((kwargs[k] for k in ('q_x', 'hidden_states', 'x')
                                              if k in kwargs), None)
            if x is None:
                raise RuntimeError('Cannot locate native transformer block input')
            y = GradientScale.apply(x, self.scale)
            if self.backbone_name == 'openai_clip':
                y = block.ln_1(y)
            elif tower == 'visual':
                y = block.norm1(y)
            y = private.up(shared(private.down(y))) * self.scale
            y = GradientScale.apply(y, 1. / self.scale)
            if isinstance(output, tuple):
                return (output[0] + y, *output[1:])
            return output + y
        return inject

    @contextmanager
    def adapters(self, tower):
        blocks = self.blocks()[0 if tower == 'visual' else 1]
        handles = []
        try:
            for layer in self.layers:
                handles.append(blocks[layer-1].register_forward_hook(self._hook(tower, layer), with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward(self, images, return_branches=False):
        if images.dtype != torch.float32:
            raise ValueError('Unified pFedMMA expects FP32 inputs')
        # Frozen upper blocks must still transmit adapter gradients. Do not use no_grad.
        with self.adapters('visual'):
            image = self.backbone.encode_image(images, normalize=True)
        with self.adapters('text'):
            text = self.backbone.encode_text(self.class_tokens, normalize=True)
        logits = self.backbone.logit_scale.exp() * image @ text.T
        return self.classification_output(logits, image, return_branches)

    def training_objective(self, images, labels, args):
        if self.classifier_head is not None:
            logits, classifier = self(images, return_branches=True)
            return dual_classification_loss(logits, classifier, labels)
        loss = F.cross_entropy(self(images), labels, weight=None, reduction='mean', label_smoothing=0.)
        return loss, {'classification':loss, 'total':loss}

    def auxiliary_state_dict(self):
        return {}

    def load_auxiliary_state_dict(self, state):
        if state:
            raise ValueError('pFedMMA has no auxiliary inference state')

    def private_buffer_state(self):
        return {}

    def load_private_buffers(self, state):
        if state:
            raise ValueError('pFedMMA has no private running buffers')
