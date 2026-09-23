import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
from network.lora import inject_lora
from network.pego import inject_pego

BIOMEDCLIP_FEAT_DIM = 512


BIOMEDCLIP_MODEL = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'


class _BiomedCLIPDynamicTextClassifier(nn.Module):
    def _init_clip(self, model, class_tokens, train_backbone, train_logit_scale):
        self.visual = model.visual
        self.text_transformer = model.text.transformer
        self.text_pooler = model.text.pooler
        self.text_proj = model.text.proj
        self.text_pad_id = model.text.config.pad_token_id

        for module in (self.visual, self.text_transformer,
                       self.text_pooler, self.text_proj):
            for p in module.parameters():
                p.requires_grad = train_backbone

        if train_logit_scale:
            self.logit_scale = nn.Parameter(model.logit_scale.detach().clone())
        else:
            self.register_buffer('logit_scale', model.logit_scale.detach().clone())
        self.register_buffer('class_tokens', class_tokens.detach().clone())
        self.num_classes = class_tokens.shape[0]

    def set_class_tokens(self, class_tokens):
        if not torch.is_tensor(class_tokens) or class_tokens.ndim != 2:
            raise ValueError('class_tokens must be a rank-2 token ID tensor')
        class_tokens = class_tokens.detach().to(
            device=self.class_tokens.device, dtype=self.class_tokens.dtype)
        self.class_tokens = class_tokens.clone()
        self.num_classes = class_tokens.shape[0]
        return self

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + 'class_tokens'
        incoming = state_dict.get(key)
        if (incoming is not None and incoming.ndim == self.class_tokens.ndim
                and incoming.shape[1:] == self.class_tokens.shape[1:]
                and incoming.shape[0] != self.class_tokens.shape[0]):
            self.class_tokens = self.class_tokens.new_empty(incoming.shape)
            self.num_classes = incoming.shape[0]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs)

    def _encode_class_text(self):
        attn_mask = (self.class_tokens != self.text_pad_id).long()
        out = self.text_transformer(
            input_ids=self.class_tokens, attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        return self.text_proj(pooled)

    def _image_features(self, x):
        return self.visual(x)

    def forward(self, x):
        image_features = F.normalize(self._image_features(x), dim=-1)
        text_features = F.normalize(self._encode_class_text(), dim=-1)
        return self.logit_scale.exp() * image_features @ text_features.t()

    def getfinalfea(self, x):
        features = self._image_features(x)
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        features = self._image_features(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPClassifier(_BiomedCLIPDynamicTextClassifier):
    """Full fine-tuning of both BiomedCLIP towers and logit scale."""
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        class_tokens = tokenizer(
            [f'a photo of a {name}.' for name in label_names])
        self._init_clip(
            model, class_tokens, train_backbone=True, train_logit_scale=True)


class BiomedCLIPLoRAClassifier(_BiomedCLIPDynamicTextClassifier):
    """LoRA fine-tuning of both frozen BiomedCLIP towers."""
    def __init__(self, num_classes=8, r=8, alpha=16.0, label_names=None,
                 dropout=0.05, official_clip_lora=False, official_fedsa_lora=False):
        super(BiomedCLIPLoRAClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        class_tokens = tokenizer(
            [f'a photo of a {name}.' for name in label_names])
        self._init_clip(
            model, class_tokens, train_backbone=False,
            train_logit_scale=False)
        if official_clip_lora:
            # The official training entry uses a fixed logit multiplier of 100.
            self.logit_scale.fill_(math.log(100.0))
        self.visual, self.text_transformer = inject_lora(
            self.visual, r=r, alpha=alpha, dropout=dropout,
            text_transformer=self.text_transformer,
            official_clip_lora=official_clip_lora,
            official_fedsa_lora=official_fedsa_lora)


class BiomedCLIPPEGOClassifier(_BiomedCLIPDynamicTextClassifier):
    """Grouped Q/K/V updates on both towers; frozen CLIP classification head."""
    def __init__(self, num_classes=8, r=4, groups=4, label_names=None):
        super().__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        if len(label_names) != num_classes:
            raise ValueError('class labels must match num_classes')
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        tokens = tokenizer([f'a photo of a {name}.' for name in label_names])
        self._init_clip(model, tokens, train_backbone=False, train_logit_scale=False)
        self.visual, self.text_transformer = inject_pego(
            self.visual, self.text_transformer, r=r, groups=groups)


class BiomedCLIPPromptClassifier(nn.Module):
    """PromptFL's generic, class-at-end CoOp prompt adapted to BiomedCLIP.

    Backbone (vision + text + projections) is fully frozen.
    Only the n_ctx context vectors `ctx` are learnable. Classification is done
    by cosine similarity between image features and text features built from
    [ctx_1 ... ctx_n classname] prompts, scaled by clip's logit_scale.
    """
    def __init__(self, num_classes=8, n_ctx=16, label_names=None, ctx_init=None):
        super(BiomedCLIPPromptClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        self.text_transformer = model.text.transformer
        self.text_pooler = model.text.pooler
        self.text_proj = model.text.proj
        self.text_pad_id = model.text.config.pad_token_id
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        self._prompt_tokenizer = tokenizer

        for p in self.visual.parameters():
            p.requires_grad = False
        for p in self.text_transformer.parameters():
            p.requires_grad = False
        for p in self.text_pooler.parameters():
            p.requires_grad = False
        for p in self.text_proj.parameters():
            p.requires_grad = False

        word_emb = self.text_transformer.embeddings.word_embeddings
        ctx_dim = word_emb.weight.shape[1]
        if n_ctx <= 0:
            raise ValueError('PromptFL context length must be positive')

        if ctx_init:
            init_text = ctx_init.replace('_', ' ')
            init_ids = tokenizer([init_text])[0]
            n_init = int((init_ids != self.text_pad_id).sum().item()) - 2
            if n_init <= 0:
                raise ValueError('ctx_init must contain text tokens')
            n_ctx = n_init
            with torch.no_grad():
                init_emb = word_emb(init_ids.unsqueeze(0))[0, 1:1 + n_ctx, :].clone()
            ctx_vectors = init_emb
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
            nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        self.n_ctx = n_ctx
        self.register_buffer('token_prefix', torch.empty(0, 1, ctx_dim))
        self.register_buffer('token_suffix', torch.empty(0, 0, ctx_dim))
        self.register_buffer('tokenized_prompts', torch.empty(0, 0, dtype=torch.long))
        self.set_class_labels(label_names)
        self.train(self.training)

    def set_class_labels(self, label_names):
        """Rebuild class-dependent buffers without replacing learned context."""
        if isinstance(label_names, str) or not label_names:
            raise ValueError('PromptFL requires a non-empty sequence of class names')
        labels = tuple(str(name).replace('_', ' ') for name in label_names)
        prefix = ' '.join(['X'] * self.n_ctx)
        tokenized = self._prompt_tokenizer(
            [f'{prefix} {name}.' for name in labels]).to(self.ctx.device)
        if tokenized.shape[1] <= self.n_ctx + 2:
            raise ValueError('context leaves no room for class tokens and SEP')
        if ((tokenized != self.text_pad_id).sum(dim=1) <= self.n_ctx + 2).any():
            raise ValueError('prompt must include context, class tokens and special tokens')
        with torch.no_grad():
            embedding = self.text_transformer.embeddings.word_embeddings(tokenized)
        self.token_prefix = embedding[:, :1, :].detach()
        self.token_suffix = embedding[:, 1 + self.n_ctx:, :].detach()
        self.tokenized_prompts = tokenized.detach()
        self.label_names = labels
        self.num_classes = len(labels)
        return self

    def train(self, mode=True):
        super().train(mode)
        # Frozen BERT has dropout unlike the original CLIP text transformer.
        # Keep the pretrained network in eval mode, with gradients to ctx intact.
        for module in (self.visual, self.text_transformer, self.text_pooler, self.text_proj):
            module.eval()
        return self

    def _build_prompts(self):
        ctx = self.ctx.unsqueeze(0).expand(self.num_classes, -1, -1)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)

    def _encode_text(self):
        prompts = self._build_prompts()
        attn_mask = (self.tokenized_prompts != self.text_pad_id).long()
        out = self.text_transformer(inputs_embeds=prompts, attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        return self.text_proj(pooled)

    def forward(self, x):
        with torch.no_grad():
            image_features = self.visual(x)
        text_features = self._encode_text()
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        return self.logit_scale.exp() * image_features @ text_features.t()

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPFedCLIPClassifier(nn.Module):
    """FedCLIP: lightweight adapter with frozen text classifier head."""
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPFedCLIPClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        # no_grad alone does not disable PubMedBERT's dropout. Cache the
        # deterministic frozen text features used by both training and testing.
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False

        with torch.no_grad():
            texts = tokenizer([f'a photo of a {name}.' for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())
        self.register_buffer('logit_scale', model.logit_scale.data.clone())

        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.img_adap = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.Tanh(),
            nn.Linear(feat_dim, feat_dim),
            nn.Softmax(dim=1),
        )

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = features * self.img_adap(features)
        features = F.normalize(features, dim=-1)
        return self.logit_scale.exp() * features @ self.text_features.t()

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = features * self.img_adap(features)
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        features = features * self.img_adap(features)
        return F.normalize(features, dim=-1)


class BiomedCLIPFedMedCLIPClassifier(nn.Module):
    """Frozen BiomedCLIP with the masked visual-output FAM.

    The private masked classifier and joint training objective live in the
    algorithm. Only FAM, including its learnable thresholds, is communicated.
    """
    text_template = 'a picture of a {name}'

    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPFedMedCLIPClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        # Freeze entire CLIP visual backbone
        self.visual = model.visual
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        for p in self.visual.parameters():
            p.requires_grad = False

        # Pre-compute and freeze class-name text features
        with torch.no_grad():
            texts = tokenizer([self.text_template.format(name=name) for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())

        feat_dim = BIOMEDCLIP_FEAT_DIM  # 512

        from network.fedmedclip_mlp import MaskedLinear, FeatureInstanceNorm
        self.fea_attn = nn.Sequential(
            MaskedLinear(feat_dim, feat_dim),
            FeatureInstanceNorm(),
            nn.ReLU(),
            MaskedLinear(feat_dim, feat_dim),
            nn.Softmax(dim=1),
        )
        self.num_classes = num_classes
        self.label_names = tuple(label_names)

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def set_class_labels(self, label_names):
        labels = tuple(label_names)
        if labels == self.label_names:
            return
        if not labels:
            raise ValueError('FedMedCLIP requires a non-empty class list')
        from util.modelsel import _build_text_features
        self.text_features = _build_text_features(
            labels, self.text_features.device, template=self.text_template)
        self.label_names, self.num_classes = labels, len(labels)

    def encode_image(self, x):
        with torch.no_grad():
            return self.visual(x).float()

    def attn_features(self, image_features):
        """Apply channel-wise attention gating: fea_attn(f) ⊙ f."""
        return image_features * self.fea_attn(image_features)

    def forward(self, x):
        feats = self.encode_image(x)
        feats = self.attn_features(feats)
        feats = F.normalize(feats, dim=-1)
        return self.logit_scale.exp() * feats @ self.text_features.t()

    def getfinalfea(self, x):
        feats = self.encode_image(x)
        feats = self.attn_features(feats)
        return [F.normalize(feats, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        feats = self.encode_image(x)
        feats = self.attn_features(feats)
        return F.normalize(feats, dim=-1)


class BiomedCLIPAdapterClassifier(nn.Module):
    """Official CLIP-Adapter for BiomedCLIP.

    Frozen BiomedCLIP (visual + text + projections). Only the adapter is
    trainable, replicating the official module:
        Linear(d, d/r, bias=False) -> ReLU -> Linear(d/r, d, bias=False) -> ReLU
    Visual features are blended with the adapter output by `ratio`:
        feat = ratio * adapter(feat) + (1 - ratio) * feat
    Classification uses cosine similarity with frozen class-name text features
    obtained via a generic template:
        'a photo of a {name}.'
    """
    text_template = 'a photo of a {name}.'

    def __init__(self, num_classes=8, label_names=None,
                 adapter_ratio=0.2, reduction=4):
        super(BiomedCLIPAdapterClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        if not label_names or len(label_names) != num_classes:
            raise ValueError('CLIP-Adapter requires one label name per class')
        if not 0 <= adapter_ratio <= 1:
            raise ValueError('CLIP-Adapter ratio must be in [0, 1]')
        if not isinstance(reduction, int) or not 1 <= reduction <= BIOMEDCLIP_FEAT_DIM:
            raise ValueError('CLIP-Adapter reduction must produce a positive hidden dimension')

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        model.float().eval()
        model.requires_grad_(False)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        for p in self.visual.parameters():
            p.requires_grad = False

        prompts = [self.text_template.format(name=str(name).replace('_', ' ')) for name in label_names]
        with torch.no_grad():
            tokens = tokenizer(prompts)
            text_features = model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())

        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.adapter = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // reduction, feat_dim, bias=False),
            nn.ReLU(inplace=True),
        )
        self.adapter_ratio = adapter_ratio
        self.reduction = reduction
        self.num_classes = num_classes
        self.label_names = tuple(label_names)

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def set_class_labels(self, label_names):
        labels = tuple(label_names)
        if labels == self.label_names:
            return
        if not labels:
            raise ValueError('CLIP-Adapter requires a non-empty class list')
        from util.modelsel import _build_text_features
        self.text_features = _build_text_features(
            [str(name).replace('_', ' ') for name in labels], self.text_features.device,
            template=self.text_template)
        self.label_names, self.num_classes = labels, len(labels)

    def _adapted_features(self, features):
        x = self.adapter(features)
        return self.adapter_ratio * x + (1 - self.adapter_ratio) * features

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x).float()
        feats = self._adapted_features(features)
        feats = F.normalize(feats, dim=-1)
        return self.logit_scale.exp() * feats @ self.text_features.t()

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x).float()
        feats = self._adapted_features(features)
        return [F.normalize(feats, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x).float()
        feats = self._adapted_features(features)
        return F.normalize(feats, dim=-1)


class BiomedCLIPLastKBlocksClassifier(nn.Module):
    """Selective Layer FT over original visual blocks (legacy class name).

    Block identities are selected by the federated algorithm, not their depth.
    All parameters outside visual.trunk.blocks remain frozen.
    """
    text_template = 'a photo of a {name}.'

    def __init__(self, num_classes=8, k=1, label_names=None):
        super(BiomedCLIPLastKBlocksClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        self.num_blocks = len(self.visual.trunk.blocks)
        if not 1 <= k <= self.num_blocks:
            raise ValueError('layer budget must be within the visual block count')
        self.selected_blocks = ()
        # Initial flags only declare the parameter budget; round 1 probes and
        # selects blocks before any optimizer update.
        self.select_blocks(range(k))

        with torch.no_grad():
            texts = tokenizer([self.text_template.format(name=name) for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        self.label_names = tuple(label_names)
        self.num_classes = num_classes

    def select_blocks(self, indices):
        indices = tuple(sorted(indices))
        if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < self.num_blocks for i in indices):
            raise ValueError('invalid visual block selection')
        for parameter in self.visual.parameters():
            parameter.requires_grad_(False)
        for idx in indices:
            self.visual.trunk.blocks[idx].requires_grad_(True)
        self.selected_blocks = indices
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        for idx in self.selected_blocks:
            self.visual.trunk.blocks[idx].train(mode)
        return self

    def set_class_labels(self, label_names):
        labels = tuple(label_names)
        if labels == self.label_names:
            return
        if not labels:
            raise ValueError('class list must be non-empty')
        from util.modelsel import _build_text_features
        self.text_features = _build_text_features(labels, self.text_features.device, template=self.text_template)
        self.label_names, self.num_classes = labels, len(labels)

    def forward(self, x):
        features = self.visual(x)
        features = F.normalize(features, dim=-1)
        return self.logit_scale.exp() * features @ self.text_features.t()

    def getfinalfea(self, x):
        features = self.visual(x)
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        features = self.visual(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPFedPGPClassifier(nn.Module):
    """FedPGP for BiomedCLIP: personalized federated prompt learning via low-rank decomposition.

    Text prompt context is decomposed as:
        ctx = U @ V + sigma
      where U (n_ctx, bottleneck), V (bottleneck, ctx_dim) are LOCAL private parameters
      (never shared), and sigma (n_ctx, ctx_dim) is the GLOBAL shared parameter
      (aggregated via FedAvg each round).

    Image encoder: frozen BiomedCLIP ViT-B/16.
    Text encoder : frozen bidirectional PubMedBERT + pooler + linear projection.
      Prompt template: [CLS] ctx[0..n_ctx-1] class_name [SEP] [PAD]...

    Training forward returns 4 outputs for combined loss:
        L_cls   = CE(logit_scale * img @ text_full.T, y)
        posi    = cos(text_0, text_sigma)    -- frozen anchor vs global (sigma) branch
        nega    = cos(text_sigma, text_full) -- global vs full personalised branch
        L_contr = CE([[posi, nega] / temp], target=0)   (target 0 => posi > nega)
        L_total = L_cls + mu * L_contr

    Only sigma is aggregated server-side; U and V remain per-client.

    Reference: "Harmonizing Generalization and Personalization in Federated Prompt
    Learning", ICML 2024. arXiv:2405.09771.
    """

    def __init__(self, num_classes=8, n_ctx=16, bottleneck=4,
                 label_names=None, ctx_init=None):
        super(BiomedCLIPFedPGPClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        self._prompt_tokenizer = tokenizer

        # --- Frozen visual encoder ---
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False

        # --- Frozen text encoder components ---
        self.text_transformer = model.text.transformer
        self.text_pooler = model.text.pooler
        self.text_proj = model.text.proj
        self.text_pad_id = model.text.config.pad_token_id
        self.register_buffer('logit_scale', model.logit_scale.data.clone())

        for p in self.text_transformer.parameters():
            p.requires_grad = False
        for p in self.text_pooler.parameters():
            p.requires_grad = False
        for p in self.text_proj.parameters():
            p.requires_grad = False

        # --- Prompt token buffers ---
        word_emb = self.text_transformer.embeddings.word_embeddings
        ctx_dim = word_emb.weight.shape[1]   # BERT hidden size (768 for PubMedBERT)

        if ctx_init:
            init_text = ctx_init.replace('_', ' ')
            init_ids = tokenizer([init_text])[0]
            n_init = int((init_ids != self.text_pad_id).sum().item()) - 2
            n_ctx = max(1, n_init)
            with torch.no_grad():
                init_emb = word_emb(init_ids.unsqueeze(0))[0, 1:1 + n_ctx, :].clone()
            sigma_init = init_emb
            U_init = torch.zeros(n_ctx, bottleneck)
            V_init = torch.zeros(bottleneck, ctx_dim)
        else:
            sigma_init = torch.empty(n_ctx, ctx_dim)
            U_init = torch.empty(n_ctx, bottleneck)
            V_init = torch.empty(bottleneck, ctx_dim)
            nn.init.normal_(sigma_init, std=0.02)
            nn.init.normal_(U_init, std=0.02)
            nn.init.normal_(V_init, std=0.02)

        # Trainable prompt parameters
        self.sigma = nn.Parameter(sigma_init)   # global (FedAvg)
        self.U = nn.Parameter(U_init)           # local  (private)
        self.V = nn.Parameter(V_init)           # local  (private)
        self.n_ctx = n_ctx
        self.register_buffer('token_prefix', torch.empty(0, 1, ctx_dim))
        self.register_buffer('token_suffix', torch.empty(0, 0, ctx_dim))
        self.register_buffer('embedding', torch.empty(0, 0, ctx_dim))
        self.register_buffer('tokenized_prompts', torch.empty(0, 0, dtype=torch.long))
        self.set_class_labels(label_names)
        self.train(self.training)

    def set_class_labels(self, label_names):
        """Rebuild all class-dependent prompt buffers; preserve sigma and U/V."""
        if isinstance(label_names, str) or not label_names:
            raise ValueError('FedPGP requires a non-empty sequence of class names')
        if self.n_ctx <= 0:
            raise ValueError('FedPGP context length must be positive')
        labels = tuple(str(name).replace('_', ' ') for name in label_names)
        prefix = ' '.join(['X'] * self.n_ctx)
        tokenized = self._prompt_tokenizer(
            [f'{prefix} {name}.' for name in labels]).to(self.sigma.device)
        if tokenized.shape[1] <= self.n_ctx + 2:
            raise ValueError('context leaves no room for class tokens and SEP')
        if ((tokenized != self.text_pad_id).sum(dim=1) <= self.n_ctx + 2).any():
            raise ValueError('prompt must include context, class tokens and special tokens')
        with torch.no_grad():
            embedding = self.text_transformer.embeddings.word_embeddings(tokenized)
        self.token_prefix = embedding[:, :1, :].detach()
        self.token_suffix = embedding[:, 1 + self.n_ctx:, :].detach()
        self.embedding = embedding.detach()
        self.tokenized_prompts = tokenized.detach()
        self.label_names = labels
        self.num_classes = len(labels)
        return self

    def train(self, mode=True):
        super().train(mode)
        # Eval disables frozen-backbone dropout without disabling autograd:
        # sigma/U/V still receive gradients through the text encoder.
        for module in (self.visual, self.text_transformer, self.text_pooler, self.text_proj):
            module.eval()
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompts(self, ctx):
        """Assemble full prompt embeddings from ctx tokens.

        Args:
            ctx: (n_ctx, ctx_dim) -- context token embeddings for one prompt variant.
        Returns:
            (n_cls, seq_len, ctx_dim)
        """
        ctx_exp = ctx.unsqueeze(0).expand(self.num_classes, -1, -1)
        return torch.cat([self.token_prefix, ctx_exp, self.token_suffix], dim=1)

    def _encode_text(self, prompts):
        """Pass prompt embeddings through frozen BERT -> pooler -> proj.

        Args:
            prompts: (n_cls, seq_len, ctx_dim)
        Returns:
            (n_cls, 512)  -- raw (un-normalised) projected text features
        """
        attn_mask = (self.tokenized_prompts != self.text_pad_id).long()
        out = self.text_transformer(inputs_embeds=prompts, attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        return self.text_proj(pooled)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x):
        """
        Training mode (model.train()):
            Returns (text_0, text_sigma, text_full, logits).
            logits computed with full ctx = U@V + sigma.
        Eval mode (model.eval()):
            Returns logits only.
        """
        with torch.no_grad():
            img_feat = self.visual(x).float()
        img_feat = F.normalize(img_feat, dim=-1)

        UV = self.U @ self.V                   # (n_ctx, ctx_dim)
        ctx = UV + self.sigma                  # (n_ctx, ctx_dim)

        text_full = F.normalize(self._encode_text(self._build_prompts(ctx)), dim=-1)
        logits = self.logit_scale.exp() * img_feat @ text_full.t()

        if self.training:
            text_sigma = F.normalize(
                self._encode_text(self._build_prompts(self.sigma)), dim=-1)
            with torch.no_grad():
                text_0 = F.normalize(self._encode_text(self.embedding), dim=-1)
            return text_0, text_sigma, text_full, logits

        return logits

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x).float()
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x).float()
        return F.normalize(features, dim=-1)


class BiomedCLIPFedSelectClassifier(BiomedCLIPLastKBlocksClassifier):
    """FedSelect partitions original visual block parameters into shared/private.

    Reuse the fixed-text classifier and frozen block boundaries from the
    selective-layer model. All original blocks are candidates; FedSelect's
    elementwise masks decide which phase updates each parameter coordinate.
    No Adapter, classifier, projection or prompt parameter is added or trained.
    """

    def __init__(self, num_classes=8, label_names=None):
        super().__init__(num_classes=num_classes, k=1, label_names=label_names)
        self.select_blocks(range(self.num_blocks))


# =============================================================================
# FedTPG — Federated Text-driven Prompt Generation (ICLR 2024)
# =============================================================================
