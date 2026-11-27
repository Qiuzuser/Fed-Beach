"""Native BiomedCLIP/OpenAI CLIP classification under one explicit protocol."""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize

from network.CLIP.unified_lora import inject_qkv, lora_layout, pego_penalties
from network.CLIP.unified_classifier import SharedClassifierMixin, dual_classification_loss
from util.clip.protocol import dataset_spec, PROMPT_METHODS, ADAPTER_METHODS, SELECTIVE_METHODS, sha256_file


def asset_identity(assets, backbone_name):
    directory = Path(assets)/backbone_name
    manifest = directory/'manifest.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'Missing {manifest}; run tools/clip/prepare_clip_unified_models.py')
    info = json.loads(manifest.read_text())
    if info.get('backbone') != backbone_name:
        raise ValueError('Asset manifest belongs to a different backbone')
    for item in info['files']:
        path = directory/item['path']
        if not path.is_file() or sha256_file(path) != item['sha256']:
            raise ValueError(f'Model asset checksum mismatch: {path}')
    import open_clip
    import timm
    import transformers
    return {'backbone': backbone_name, 'architecture': 'ViT-B/16',
            'repository': info['repository'], 'revision': info.get('revision', info.get('weight_identity')),
            'files_sha256': {x['path']: x['sha256'] for x in info['files']},
            'packages': {'torch': torch.__version__, 'open_clip': open_clip.__version__,
                         'timm': timm.__version__, 'transformers': transformers.__version__}}


def load_native(assets, backbone_name):
    import open_clip
    directory = Path(assets)/backbone_name
    if backbone_name == 'biomedclip':
        from open_clip.model import CustomTextCLIP
        from open_clip.tokenizer import HFTokenizer
        config = copy.deepcopy(json.loads((directory/'open_clip_config.json').read_text())['model_cfg'])
        config['text_cfg']['hf_model_name'] = str(directory.resolve())
        config['text_cfg']['hf_tokenizer_name'] = str(directory.resolve())
        config['text_cfg']['hf_model_pretrained'] = False
        model = CustomTextCLIP(**config)
        open_clip.load_checkpoint(model, str(directory/'open_clip_pytorch_model.bin'), strict=True)
        tokenizer = HFTokenizer(str(directory.resolve()), context_length=256)
    elif backbone_name == 'openai_clip':
        # The checksum-pinned official file is TorchScript, not a weights-only pickle.
        from open_clip.model import build_model_from_openai_state_dict
        scripted = torch.jit.load(str(directory/'ViT-B-16.pt'), map_location='cpu')
        model = build_model_from_openai_state_dict(scripted.state_dict(), quick_gelu=True,
                                                   cast_dtype=torch.float32).float()
        del scripted
        tokenizer = open_clip.get_tokenizer('ViT-B-16', context_length=77)
    else:
        raise ValueError('Unsupported CLIP backbone')
    return model.float(), tokenizer


class UnifiedCLIP(SharedClassifierMixin, nn.Module):
    def __init__(self, backbone, tokenizer, backbone_name, method, seed=0, dataset='isic',
                 classifier_head=False):
        super().__init__()
        self.backbone = backbone.float()
        self.method, self.backbone_name = method, backbone_name
        self.reference_params = sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale = float(backbone.logit_scale.detach())
        spec = dataset_spec(dataset)
        self.num_classes = len(spec['classes'])
        self.register_buffer('class_tokens', tokenizer([spec['template'].format(class_name=c) for c in spec['class_names']]))
        expected = 256 if backbone_name == 'biomedclip' else 77
        if self.class_tokens.shape != (self.num_classes, expected):
            raise ValueError('Tokenizer must retain all dataset class candidates and native context length')
        if method == 'fedavg':
            backbone.requires_grad_(True)
            self.lora_entries = []
        else:
            self.lora_entries = inject_qkv(backbone, backbone_name, method, seed)
        self.lora_summary = lora_layout(self.lora_entries) if self.lora_entries else None
        self.train(False)
        self.init_classifier(classifier_head, seed, backbone_name, dataset)
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        if self.method != 'fedavg':
            self.backbone.eval()  # original dropout stays disabled; LoRA has no dropout
        return self

    def forward(self, images, return_branches=False):
        if images.dtype != torch.float32:
            raise ValueError('Unified CLIP expects normalized FP32 RGB inputs')
        # Native text masking, positional embeddings, pooling and projections remain intact.
        # Cache only weight parametrizations within this forward, never text features across updates.
        with parametrize.cached():
            image_features = self.backbone.encode_image(images, normalize=True)
            text_features = self.backbone.encode_text(self.class_tokens, normalize=True)
            image_text_logits = self.backbone.logit_scale.exp() * image_features @ text_features.T
            return self.classification_output(image_text_logits, image_features, return_branches)

    def training_objective(self, images, labels, args):
        image_text_logits, classifier_logits = self(images, return_branches=True)
        total, parts = dual_classification_loss(image_text_logits, classifier_logits, labels)
        if self.method == 'fedpego':
            preserve, diversify = pego_penalties(self.lora_entries)
            regularization = args.pego_lambda * (preserve + diversify)
            total = total + regularization
            parts.update(preserve=preserve, diversify=diversify, regularization=regularization, total=total)
        return total, parts


def build_model(args):
    identity = asset_identity(args.assets, args.backbone)
    native, tokenizer = load_native(args.assets, args.backbone)
    if args.alg == 'fedavg_lastk':
        from network.CLIP.unified_lastk import UnifiedLastKCLIP
        return UnifiedLastKCLIP(native, tokenizer, args), identity
    if args.alg in SELECTIVE_METHODS:
        from network.CLIP.unified_selective import UnifiedSelectiveCLIP
        model=UnifiedSelectiveCLIP(native,tokenizer,args)
        if len(model.vision_blocks)!=12:raise ValueError('The CLIP benchmark requires 12 vision blocks')
        return model,identity
    if args.alg == 'pfedmma':
        from network.CLIP.unified_mma import UnifiedMMACLIP
        return UnifiedMMACLIP(native,tokenizer,args),identity
    if args.alg in ADAPTER_METHODS:
        from network.CLIP.unified_adapter import UnifiedAdapterCLIP
        return UnifiedAdapterCLIP(native,tokenizer,args),identity
    if args.alg in PROMPT_METHODS:
        from network.CLIP.unified_prompt import UnifiedPromptCLIP
        return UnifiedPromptCLIP(native, tokenizer, args), identity
    return UnifiedCLIP(native, tokenizer, args.backbone, args.alg, args.seed,
                       dataset=getattr(args, 'dataset', 'isic'),
                       classifier_head=getattr(args, 'classifier_head', False)), identity
