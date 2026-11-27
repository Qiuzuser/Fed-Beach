"""Fixed final visual blocks with the common shared classification head."""
import torch
from torch import nn

from network.CLIP.unified_classifier import SharedClassifierMixin, dual_classification_loss
from util.clip.protocol import spec_for


class UnifiedLastKCLIP(SharedClassifierMixin, nn.Module):
    def __init__(self, backbone, tokenizer, args):
        super().__init__()
        if args.alg != 'fedavg_lastk':
            raise ValueError('Fixed last-k model requires fedavg_lastk')
        self.method, self.backbone_name = args.alg, args.backbone
        self.backbone = backbone.float().requires_grad_(False).eval()
        self.reference_params = sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale = float(backbone.logit_scale.detach())
        if args.backbone == 'biomedclip':
            blocks = backbone.visual.trunk.blocks
            prefix = 'backbone.visual.trunk.blocks.'
        elif args.backbone == 'openai_clip':
            blocks = backbone.visual.transformer.resblocks
            prefix = 'backbone.visual.transformer.resblocks.'
        else:
            raise ValueError('Unsupported last-k CLIP backbone')
        if len(blocks) != 12 or isinstance(args.last_k, bool) or not isinstance(args.last_k, int) or not 1 <= args.last_k <= 12:
            raise ValueError('Last-k FT requires 12 vision blocks and integer k in 1..12')
        self.selected_blocks = tuple(range(12 - args.last_k, 12))
        for index in self.selected_blocks:
            blocks[index].requires_grad_(True)
        prefixes = tuple(f'{prefix}{index}.' for index in self.selected_blocks)
        self.block_parameter_names = tuple(n for n, _ in self.named_parameters() if n.startswith(prefixes))

        spec = spec_for(args)
        self.num_classes = len(spec['classes'])
        tokens = tokenizer([spec['template'].format(class_name=c) for c in spec['class_names']])
        if tokens.shape != (self.num_classes, 256 if args.backbone == 'biomedclip' else 77):
            raise ValueError('Last-k FT requires all class texts and the native context length')
        self.register_buffer('class_tokens', tokens)
        with torch.no_grad():
            self.register_buffer('text_features', backbone.encode_text(tokens, normalize=True).float().detach())
        self.init_classifier(args.classifier_head, args.seed, args.backbone, spec['name'],
                             width=self.text_features.shape[-1])
        self.lastk_summary = {
            'version': 'fixed_visual_lastk_v1', 'last_k': args.last_k,
            'total_visual_blocks': len(blocks),
            'selected_blocks_one_based': [i + 1 for i in self.selected_blocks],
            'block_parameter_names': list(self.block_parameter_names),
            'visual_trainable_parameters': sum(p.numel() for p in backbone.parameters() if p.requires_grad),
            'visual_candidate_parameters': sum(p.numel() for block in blocks for p in block.parameters()),
            'classifier_parameters': sum(p.numel() for p in self.classifier_head.parameters()) if self.classifier_head is not None else 0,
            'private_parameters': 0, 'selection': 'fixed_all_clients_all_rounds',
            'scope': 'complete_original_visual_blocks_including_attention_ffn_layernorm',
            'frozen': 'earlier_blocks_embeddings_outer_norms_projections_text_logit_scale',
        }
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        # Disable native dropout while retaining autograd for the selected blocks
        # and the frozen final normalization/projection after them.
        self.backbone.eval()
        return self

    def forward(self, images, return_branches=False):
        if images.dtype != torch.float32:
            raise ValueError('Last-k CLIP expects normalized FP32 RGB inputs')
        image = self.backbone.encode_image(images, normalize=True)
        logits = self.backbone.logit_scale.exp() * image @ self.text_features.T
        return self.classification_output(logits, image, return_branches)

    def training_objective(self, images, labels, args):
        image_text, classifier = self(images, return_branches=True)
        return dual_classification_loss(image_text, classifier, labels)

    def auxiliary_state_dict(self):
        return {'text_features': self.text_features.detach().cpu().clone()}

    @torch.no_grad()
    def load_auxiliary_state_dict(self, state):
        if set(state) != {'text_features'}:
            raise ValueError('Invalid last-k frozen text state')
        value = state['text_features']
        if value.shape != self.text_features.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Invalid last-k frozen text shape or precision')
        self.text_features.copy_(value)
