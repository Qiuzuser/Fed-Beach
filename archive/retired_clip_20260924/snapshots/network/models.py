import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import open_clip
from network.lora import inject_lora, inject_lora_frozen_a
from network.pego import inject_pego
from network.prompt import PromptedViTEncoder, OTPViTEncoder, APTViTEncoder

BIOMEDCLIP_FEAT_DIM = 512


class AlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            OrderedDict([
                ('conv1', nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2)),
                ('bn1', nn.BatchNorm2d(64)),
                ('relu1', nn.ReLU(inplace=True)),
                ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),

                ('conv2', nn.Conv2d(64, 192, kernel_size=5, padding=2)),
                ('bn2', nn.BatchNorm2d(192)),
                ('relu2', nn.ReLU(inplace=True)),
                ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),

                ('conv3', nn.Conv2d(192, 384, kernel_size=3, padding=1)),
                ('bn3', nn.BatchNorm2d(384)),
                ('relu3', nn.ReLU(inplace=True)),

                ('conv4', nn.Conv2d(384, 256, kernel_size=3, padding=1)),
                ('bn4', nn.BatchNorm2d(256)),
                ('relu4', nn.ReLU(inplace=True)),

                ('conv5', nn.Conv2d(256, 256, kernel_size=3, padding=1)),
                ('bn5', nn.BatchNorm2d(256)),
                ('relu5', nn.ReLU(inplace=True)),
                ('maxpool5', nn.MaxPool2d(kernel_size=3, stride=2)),
            ])
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            OrderedDict([
                ('fc1', nn.Linear(256 * 6 * 6, 4096)),
                ('bn6', nn.BatchNorm1d(4096)),
                ('relu6', nn.ReLU(inplace=True)),

                ('fc2', nn.Linear(4096, 4096)),
                ('bn7', nn.BatchNorm1d(4096)),
                ('relu7', nn.ReLU(inplace=True)),

                ('fc3', nn.Linear(4096, num_classes)),
            ])
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def getallfea(self, x):
        fealist = []
        for i in range(len(self.features)):
            if i in [1, 5, 9, 12, 15]:
                fealist.append(x.clone().detach())
            x = self.features[i](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        for i in range(len(self.classifier)):
            if i in [1, 4]:
                fealist.append(x.clone().detach())
            x = self.classifier[i](x)
        return fealist

    def getfinalfea(self, x):
        for i in range(len(self.features)):
            x = self.features[i](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        for i in range(len(self.classifier)):
            if i == 6:
                return [x]
            x = self.classifier[i](x)
        return x

    def get_sel_fea(self, x, plan=0):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if plan == 0:
            y = x
        elif plan == 1:
            y = self.classifier[5](self.classifier[4](self.classifier[3](
                self.classifier[2](self.classifier[1](self.classifier[0](x))))))
        else:
            y = []
            y.append(x)
            x = self.classifier[2](self.classifier[1](self.classifier[0](x)))
            y.append(x)
            x = self.classifier[5](self.classifier[4](self.classifier[3](x)))
            y.append(x)
            y = torch.cat(y, dim=1)
        return y


class PamapModel(nn.Module):
    def __init__(self, n_feature=64, out_dim=10):
        super(PamapModel, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels=27, out_channels=16, kernel_size=(1, 9))
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=2)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=(1, 9))
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=2)
        self.fc1 = nn.Linear(in_features=32*44, out_features=n_feature)
        self.fc1_relu = nn.ReLU()
        self.fc2 = nn.Linear(in_features=n_feature, out_features=out_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        x = self.pool2(self.relu2(self.bn2(x)))
        x = x.reshape(-1, 32 * 44)
        feature = self.fc1_relu(self.fc1(x))
        out = self.fc2(feature)
        return out

    def getallfea(self, x):
        fealist = []
        x = self.conv1(x)
        fealist.append(x.clone().detach())
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        fealist.append(x.clone().detach())
        return fealist

    def getfinalfea(self, x):
        x = self.conv1(x)
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        x = self.pool2(self.relu2(self.bn2(x)))
        x = x.reshape(-1, 32 * 44)
        feature = self.fc1_relu(self.fc1(x))
        return [feature]

    def get_sel_fea(self, x, plan=0):
        if plan == 0:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.reshape(-1, 32 * 44)
            fealist = x
        elif plan == 1:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.reshape(-1, 32 * 44)
            feature = self.fc1_relu(self.fc1(x))
            fealist = feature
        else:
            fealist = []
            x = self.conv1(x)
            x = self.pool1(self.relu1(self.bn1(x)))
            fealist.append(x.view(x.shape[0], -1))
            x = self.conv2(x)
            x = self.pool2(self.relu2(self.bn2(x)))
            fealist.append(x.view(x.shape[0], -1))
            x = x.reshape(-1, 32 * 44)
            feature = self.fc1_relu(self.fc1(x))
            fealist.append(feature)
            fealist = torch.cat(fealist, dim=1)
        return fealist


class lenet5v(nn.Module):
    def __init__(self):
        super(lenet5v, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.bn1 = nn.BatchNorm2d(6)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(256, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 11)

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.view(y.shape[0], -1)
        y = self.fc1(y)
        y = self.relu3(y)
        y = self.fc2(y)
        y = self.relu4(y)
        y = self.fc3(y)
        return y

    def getallfea(self, x):
        fealist = []
        y = self.conv1(x)
        fealist.append(y.clone().detach())
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        fealist.append(y.clone().detach())
        return fealist

    def getfinalfea(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.view(y.shape[0], -1)
        return [y]

    def get_sel_fea(self, x, plan=0):
        if plan == 0:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            fealist = x
        elif plan == 1:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            x = self.relu3(self.fc1(x))
            x = self.relu4(self.fc2(x))
            fealist = x
        else:
            fealist = []
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            fealist.append(x)
            x = self.relu3(self.fc1(x))
            fealist.append(x)
            x = self.relu4(self.fc2(x))
            fealist.append(x)
            fealist = torch.cat(fealist, dim=1)
        return fealist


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


class BiomedCLIPFFALoRAClassifier(_BiomedCLIPDynamicTextClassifier):
    """FFA-LoRA for both frozen BiomedCLIP towers with only B trainable."""
    def __init__(self, num_classes=8, r=8, alpha=8.0, label_names=None):
        super(BiomedCLIPFFALoRAClassifier, self).__init__()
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
        self.visual, self.text_transformer = inject_lora_frozen_a(
            self.visual, r=r, alpha=alpha,
            text_transformer=self.text_transformer)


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


class BiomedCLIPOTPClassifier(nn.Module):
    """FedOTP (GLP-OT) for BiomedCLIP with Unbalanced Optimal Transport.

    Two groups of CoOp-style text prompts (ctx shape [N=2, n_ctx, dim]):
      - ctx[0]: global prompt, FedAvg-aggregated across clients
      - ctx[1]: local  prompt, kept private per-client
    Visual encoder, text encoder and all projections are frozen.
    Classification: per-image, build N*num_classes prompts, encode to text
    features [N, C, d]; encode image to patch token features [M, d]; compute
    an unbalanced OT plan (Dykstra's algorithm) between patches and the N
    prompt groups per (image, class). The unbalanced formulation relaxes the
    image-side constraint (T @ 1 <= alpha), allowing prompts to focus only on
    the most relevant patches. Logits = logit_scale * sum(T * sim).
    """
    def __init__(self, num_classes=8, n_ctx=16, label_names=None,
                 ot_eps=0.1, ot_thresh=1e-3, ot_max_iter=100,
                 top_percent=1.0):
        super(BiomedCLIPOTPClassifier, self).__init__()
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

        for p in self.parameters():
            p.requires_grad = False

        word_emb = self.text_transformer.embeddings.word_embeddings
        ctx_dim = word_emb.weight.shape[1]
        self.N = 2

        ctx_vectors = torch.empty(self.N, n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        self.n_ctx = n_ctx

        prompt_prefix = ' '.join(['X'] * n_ctx)
        prompts = [f'{prompt_prefix} {name}.' for name in label_names]
        tokenized = tokenizer(prompts)
        with torch.no_grad():
            embedding = word_emb(tokenized)
        self.register_buffer('token_prefix', embedding[:, :1, :])
        self.register_buffer('token_suffix', embedding[:, 1 + n_ctx:, :])
        self.register_buffer('tokenized_prompts', tokenized)
        self.num_classes = num_classes

        self.ot_eps = ot_eps
        self.ot_thresh = ot_thresh
        self.ot_max_iter = ot_max_iter
        self.top_percent = top_percent

    def _build_prompts(self):
        ctx = self.ctx.unsqueeze(1).expand(-1, self.num_classes, -1, -1)
        ctx = ctx.reshape(self.N * self.num_classes, self.n_ctx, -1)
        prefix = self.token_prefix.repeat(self.N, 1, 1)
        suffix = self.token_suffix.repeat(self.N, 1, 1)
        return torch.cat([prefix, ctx, suffix], dim=1)

    def _encode_text(self):
        prompts = self._build_prompts()
        tokenized = self.tokenized_prompts.repeat(self.N, 1)
        attn_mask = (tokenized != self.text_pad_id).long()
        out = self.text_transformer(inputs_embeds=prompts, attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        feats = self.text_proj(pooled)
        return feats.view(self.N, self.num_classes, -1)

    def _encode_image_tokens(self, x):
        trunk = self.visual.trunk
        with torch.no_grad():
            y = trunk.patch_embed(x)
            y = trunk._pos_embed(y)
            y = trunk.patch_drop(y)
            y = trunk.norm_pre(y)
            y = trunk.blocks(y)
            y = trunk.norm(y)
            # Project ALL tokens to 512-dim aligned space (like OpenAI CLIP)
            y = y @ self.visual.head.proj.weight.T
        return y

    def _unbalanced_ot(self, K, alpha, beta):
        """Unbalanced OT via Dykstra's algorithm (paper Eq. 8-9).

        Matches official entropic_COT_fast implementation exactly.
        Relaxes the image-side constraint: T @ 1 <= alpha, so prompts only
        attend to the most relevant patches (controlled by top_percent).

        Args:
            K: [batch, M, N] - Gibbs kernel exp(-C/eps)
            alpha: [batch, M] - image-side marginal (uniform 1/M)
            beta: [batch, N] - text-side marginal (scaled by top_percent)
        Returns:
            T: [batch, M, N] - optimal transport plan
        """
        # Marginals encoded into normalized kernels (official: Kp = diag(1/a) @ K)
        Kp = K / (alpha.unsqueeze(-1) + 1e-8)  # [batch, M, N]
        Kq = K.permute(0, 2, 1) / (beta.unsqueeze(-1) + 1e-8)  # [batch, N, M]

        # dx = ones, dy = ones (official uses ones in iteration, NOT alpha/beta)
        dx = torch.ones_like(alpha)  # [batch, M]
        dy = torch.ones_like(beta)   # [batch, N]
        u = dx.clone()
        v = dy.clone()

        for _ in range(self.ot_max_iter):
            v0 = v
            # u = min(dx / (Kp @ v), dx)  -- relaxed image-side constraint
            temp = dx / (torch.matmul(Kp, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
            u = torch.minimum(temp, dx)
            # v = dy / (Kq @ u)  -- hard text-side constraint
            v = dy / (torch.matmul(Kq, u.unsqueeze(-1)).squeeze(-1) + 1e-8)

            err = (v - v0).abs().mean()
            if err.item() < self.ot_thresh:
                break

        # T* = diag(u) @ K @ diag(v)
        T = u.unsqueeze(-1) * K * v.unsqueeze(-2)
        return T

    def forward(self, x):
        B = x.shape[0]
        image_tokens = self._encode_image_tokens(x)
        M = image_tokens.shape[1]

        text_feats = self._encode_text()

        image_tokens = F.normalize(image_tokens, dim=-1)
        text_feats = F.normalize(text_feats, dim=-1)

        sim = torch.einsum('bmd,ncd->bnmc', image_tokens, text_feats)
        sim = sim.permute(0, 3, 2, 1).contiguous().view(B * self.num_classes, M, self.N)

        # Unbalanced OT marginals (paper Eq. 6):
        #   alpha: uniform over M patches (image side, relaxed constraint)
        #   beta: uniform over N prompts, scaled by top_percent (text side, hard constraint)
        alpha = torch.full((B * self.num_classes, M), 1.0 / M, dtype=sim.dtype, device=sim.device)
        beta = torch.full((B * self.num_classes, self.N), 1.0 / self.N, dtype=sim.dtype, device=sim.device) * self.top_percent

        # Compute OT plan (official: gradients flow through OT to prompts)
        wdist = 1.0 - sim
        K = torch.exp(-wdist / self.ot_eps)
        T = self._unbalanced_ot(K, alpha, beta)
        if torch.isnan(T).any():
            T = torch.full_like(T, 1.0 / (M * self.N))

        sim_op = (T * sim).sum(dim=(1, 2)).view(B, self.num_classes)
        return self.logit_scale.exp() * sim_op

    def getfinalfea(self, x):
        with torch.no_grad():
            f = self.visual(x)
        return [F.normalize(f, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            f = self.visual(x)
        return F.normalize(f, dim=-1)


class BiomedCLIPAPTClassifier(nn.Module):
    """Official FedAPT for BiomedCLIP.

    CoOp-style class-specific text prompts with per-domain key modulation.
      - ctx_global [num_classes, n_ctx, dim]: learnable class-specific contexts (FedAvg)
      - cquery [Linear(512, n_clients)]: domain classifier head (FedAvg)
      - keys [n_clients, n_ctx, dim]: frozen random domain keys (shared seed)
    Prompt is built as ctx_global + ctx_global * key, where:
      - on the client (forward(x, client_id)): key = keys[client_id]
      - on the server (forward(x)): key = sum_i softmax(cquery(img))_i * keys[i]
    Classification: cosine similarity logit_scale * img @ text.T
    """
    def __init__(self, num_classes=8, n_ctx=16, n_clients=6,
                 label_names=None, seed=0, tempr=0.01):
        super(BiomedCLIPAPTClassifier, self).__init__()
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

        for p in self.parameters():
            p.requires_grad = False

        word_emb = self.text_transformer.embeddings.word_embeddings
        ctx_dim = word_emb.weight.shape[1]
        self.n_ctx = n_ctx
        self.num_classes = num_classes
        self.n_clients = n_clients
        self.tempr = tempr

        ctx_vectors = torch.empty(num_classes, n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx_global = nn.Parameter(ctx_vectors)

        self.cquery = nn.Linear(BIOMEDCLIP_FEAT_DIM, n_clients, bias=False)
        for p in self.cquery.parameters():
            p.requires_grad = True

        g = torch.Generator().manual_seed(int(seed))
        keys = torch.rand(n_clients, n_ctx, ctx_dim, generator=g)
        self.register_buffer('keys', keys)

        prompt_prefix = ' '.join(['X'] * n_ctx)
        prompts = [f'{prompt_prefix} {name}.' for name in label_names]
        tokenized = tokenizer(prompts)
        with torch.no_grad():
            embedding = word_emb(tokenized)
        self.register_buffer('token_prefix', embedding[:, :1, :])
        self.register_buffer('token_suffix', embedding[:, 1 + n_ctx:, :])
        self.register_buffer('tokenized_prompts', tokenized)

    def _encode_text(self, ctx):
        prompts = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)
        attn_mask = (self.tokenized_prompts != self.text_pad_id).long()
        out = self.text_transformer(inputs_embeds=prompts, attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        return self.text_proj(pooled)

    def _image_features(self, x):
        with torch.no_grad():
            f = self.visual(x)
        return f

    def forward(self, x, client_id=None):
        """If client_id is given (training on client `client_id`):
              returns (domain_logits [B, n_clients], class_logits [B, num_classes])
           Else (server-side eval):
              returns class_logits [B, num_classes]
        """
        img = self._image_features(x)
        domain_logits = self.cquery(img)
        img_norm = F.normalize(img, dim=-1)
        logit_scale = self.logit_scale.exp()

        if client_id is not None:
            key = self.keys[client_id]
            ctx = self.ctx_global + self.ctx_global * key.unsqueeze(0)
            text_feats = self._encode_text(ctx)
            text_feats = F.normalize(text_feats, dim=-1)
            class_logits = logit_scale * img_norm @ text_feats.t()
            return domain_logits, class_logits

        dis = domain_logits
        dis = (dis - dis.mean(dim=1, keepdim=True)) / (dis.std(dim=1, keepdim=True) + 1e-8)
        weights = torch.softmax(dis / self.tempr, dim=1)

        logits_list = []
        for b in range(img.shape[0]):
            mixed_key = (weights[b].unsqueeze(-1).unsqueeze(-1) * self.keys).sum(dim=0)
            ctx = self.ctx_global + self.ctx_global * mixed_key.unsqueeze(0)
            text_feats = self._encode_text(ctx)
            text_feats = F.normalize(text_feats, dim=-1)
            logits_list.append(logit_scale * img_norm[b] @ text_feats.t())
        return torch.stack(logits_list, dim=0)

    def getfinalfea(self, x):
        with torch.no_grad():
            f = self.visual(x)
        return [F.normalize(f, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            f = self.visual(x)
        return F.normalize(f, dim=-1)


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


class BiomedCLIPFACMICClassifier(nn.Module):
    """Official FACMIC for BiomedCLIP.

    Frozen BiomedCLIP (vision + text + projections). Only one attention
    adapter `fea_attn` is trainable, matching FACMIC's ClipModelat design:
        fea_attn = Linear -> BatchNorm1d -> LeakyReLU -> Linear -> Softmax
    Image features go through attn-gating (element-wise mul). Classification
    uses cosine similarity between attn-gated image features and frozen
    class-name text features (zero-shot style).
    """
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPFACMICClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        for p in self.visual.parameters():
            p.requires_grad = False

        with torch.no_grad():
            texts = tokenizer([f'a photo of a {name}.' for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())

        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.fea_attn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.LeakyReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.Softmax(dim=1),
        )
        self.num_classes = num_classes

    def encode_image(self, x):
        with torch.no_grad():
            return self.visual(x).float()

    def attn_features(self, image_features):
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


class BiomedCLIPLPPClassifier(nn.Module):
    """LP++: Linear Probe with learnable per-class alpha weights.

    LP++ learns both a vision classifier and per-class mixing weights (alpha)
    that blend vision and text logits: logits = vision_logits + alpha * text_logits

    Reference: https://arxiv.org/abs/2404.02285
    """
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPLPPClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        feat_dim = BIOMEDCLIP_FEAT_DIM

        # Vision classifier with bias (initialized with centroids during training)
        self.fc = nn.Linear(feat_dim, num_classes, bias=True)

        # Per-class alpha weights for blending vision and text logits
        # Initialized to 1.0, will be updated during training
        self.alpha_vec = nn.Parameter(torch.ones(1, num_classes))

        # Store text features for computing text logits
        if label_names is not None:
            with torch.no_grad():
                texts = tokenizer([f'a photo of a {name}.' for name in label_names])
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
            # Register as buffer (not trainable, but saved with model)
            self.register_buffer('text_weights', text_features.float().t())
        else:
            self.register_buffer('text_weights', None)

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = F.normalize(features, dim=-1)

        # Vision logits from learnable classifier
        vision_logits = self.fc(features)

        # Text logits from frozen text embeddings
        if self.text_weights is not None:
            text_logits = features @ self.text_weights
            # LP++ formula: logits = vision_logits + alpha * text_logits
            logits = vision_logits + self.alpha_vec * text_logits
        else:
            logits = vision_logits

        return logits

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = F.normalize(features, dim=-1)
        return [features]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPBitFitClassifier(nn.Module):
    """BitFit: only bias parameters are trainable, with frozen text classifier head."""
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPBitFitClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        for name, p in self.visual.named_parameters():
            if 'bias' in name:
                p.requires_grad = True

        with torch.no_grad():
            texts = tokenizer([f'a photo of a {name}.' for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())
        self.register_buffer('logit_scale', model.logit_scale.data.clone())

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


class BiomedCLIPZeroShotClassifier(nn.Module):
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPZeroShotClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        fc = nn.Linear(BIOMEDCLIP_FEAT_DIM, num_classes, bias=False)
        if label_names is not None:
            with torch.no_grad():
                texts = tokenizer([f'a photo of a {name}.' for name in label_names])
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
            fc.weight = nn.Parameter(text_features.float(), requires_grad=False)
        self.fc = fc
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = F.normalize(features, dim=-1)
        return self.logit_scale.exp() * self.fc(features)

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPFAACLIPClassifier(nn.Module):
    """FAA-CLIP for BiomedCLIP: Federated Adversarial Adaptation of CLIP (arXiv:2503.05776).

    Architecture
    ------------
    * Frozen BiomedCLIP: ViT-B/16 image tower + bidirectional PubMedBERT text tower.
    * Trainable ``fea_attn`` (Feature Adaptation Module, FAM) — channel-wise gating:
          Linear(512,512) -> BatchNorm1d(512) -> LeakyReLU -> Linear(512,512) -> Softmax(1)
      Applied as: ``I* = fea_attn(I) ⊙ I``  (Hadamard / element-wise product, paper §III-B)
    * Only ``fea_attn`` is aggregated across clients via FedAvg (paper Eq. 7).

    Training losses (implemented in alg/faaclip.py, paper §III-B)
    --------------------------------------------------------------
    1. Symmetric CLIP InfoNCE  L_contr  (paper Eq. 4):
       Per-sample class-name text features indexed from the frozen per-class
       text matrix by ground-truth label form a batch-diagonal contrastive target:
       L_contr = (CE(S, diag) + CE(S^T, diag)) / 2
    2. Adversarial domain alignment  L_DA  (paper Eq. 5-6):
       GRL + Discriminator (8-layer MLP). Source attended features enter with
       full gradient; target attended features are computed under torch.no_grad.
       Discriminator: Linear->BN->ReLU->Linear->BN->ReLU->Linear->Sigmoid
    Total loss: L = L_contr + λ·L_DA,  λ = 0.5  (paper §IV-B)

    Optimizer (paper §IV-B)
    -----------------------
    Adam([fea_attn.params, domain_classifier.params],
         lr=5e-5, betas=(0.9,0.98), eps=1e-6, weight_decay=0.02)

    Evaluation / forward
    --------------------
    Standard zero-shot cosine similarity over all frozen class-name text features.

    Notes
    -----
    Both image and text encoders are fully frozen (requires_grad=False).
    Only the 512-d projected output space (BIOMEDCLIP_FEAT_DIM) is used.
    """

    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPFAACLIPClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        for p in self.visual.parameters():
            p.requires_grad = False

        # Frozen per-class text features for zero-shot classification and
        # for indexing per-sample text targets in the InfoNCE contrastive loss.
        with torch.no_grad():
            texts = tokenizer([f'a photo of a {name}.' for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())

        feat_dim = BIOMEDCLIP_FEAT_DIM
        # Feature attention module: same structure as FACMIC / FAA-CLIP reference.
        self.fea_attn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.LeakyReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.Softmax(dim=1),
        )
        self.num_classes = num_classes

    def encode_image(self, x):
        with torch.no_grad():
            return self.visual(x).float()

    def attn_features(self, image_features):
        """Apply channel-wise attention gating: fea_attn(f) * f."""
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


class BiomedCLIPSurgicalFTClassifier(nn.Module):
    """Surgical Fine-Tuning for BiomedCLIP (arXiv:2210.11466).

    Selectively unfreezes specific components of the BiomedCLIP ViT-B/16 visual
    encoder while keeping all other components frozen. Text features are always
    pre-computed and frozen.

    ViT structure (BiomedCLIP ViT-B/16, 12 blocks, 86 M params total)
    -------------------------------------------------------------------
    trunk.patch_embed              patch embedding (~600 K)
    trunk.blocks[0..11]            transformer blocks, 7.1 M each
    trunk.norm                     final LayerNorm (~1.5 K)
    visual.head = Drop + Linear(768→512)   CLIP projection (~400 K)

    tune_option choices
    -------------------
    'all'        : all 86 M visual params – intended for auto_tune modes
    'first_n'    : first n_blocks transformer blocks only
    'last_n'     : last n_blocks blocks + trunk.norm + visual.head  (default: n=4 → ~29 M)
    'head_only'  : only the CLIP projection head (visual.head, ~400 K)
    'norm_head'  : trunk.norm + visual.head (~401 K)
    'patch_embed': only patch embedding (~600 K)

    In surgicalft.py the algorithm optionally applies per-layer LR scaling:
        auto_tune='none' : uniform LR on trainable params (static surgical)
        auto_tune='RGN'  : LR ∝ ‖grad‖/‖param‖  (Relative Gradient Norms)
        auto_tune='eb'   : LR = 1 if EB-score ≥ 0.95 else 0  (Entropy-Based)

    The forward pass does NOT use torch.no_grad() so that gradients propagate
    through whichever blocks have requires_grad=True.

    Reference: "Surgical Fine-Tuning Improves Adaptation to Distribution Shifts",
    ICLR 2023. arXiv:2210.11466.
    """

    def __init__(self, num_classes=8, label_names=None,
                 tune_option='last_n', n_blocks=4):
        super(BiomedCLIPSurgicalFTClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        self.visual = model.visual

        # ── Step 1: freeze everything ──────────────────────────────────────
        for p in self.visual.parameters():
            p.requires_grad = False

        # ── Step 2: selectively unfreeze based on tune_option ──────────────
        trunk = self.visual.trunk
        n_total = len(trunk.blocks)   # 12 for ViT-B/16

        if tune_option == 'all':
            for p in self.visual.parameters():
                p.requires_grad = True

        elif tune_option == 'first_n':
            k = min(n_blocks, n_total)
            for block in trunk.blocks[:k]:
                for p in block.parameters():
                    p.requires_grad = True

        elif tune_option == 'last_n':
            k = min(n_blocks, n_total)
            for block in trunk.blocks[n_total - k:]:
                for p in block.parameters():
                    p.requires_grad = True
            # Include final norm and CLIP projection head
            if hasattr(trunk, 'norm') and trunk.norm is not None:
                for p in trunk.norm.parameters():
                    p.requires_grad = True
            if hasattr(self.visual, 'head') and self.visual.head is not None:
                for p in self.visual.head.parameters():
                    p.requires_grad = True

        elif tune_option == 'head_only':
            if hasattr(self.visual, 'head') and self.visual.head is not None:
                for p in self.visual.head.parameters():
                    p.requires_grad = True

        elif tune_option == 'norm_head':
            if hasattr(trunk, 'norm') and trunk.norm is not None:
                for p in trunk.norm.parameters():
                    p.requires_grad = True
            if hasattr(self.visual, 'head') and self.visual.head is not None:
                for p in self.visual.head.parameters():
                    p.requires_grad = True

        elif tune_option == 'patch_embed':
            if hasattr(trunk, 'patch_embed') and trunk.patch_embed is not None:
                for p in trunk.patch_embed.parameters():
                    p.requires_grad = True

        else:
            raise ValueError(f"Unknown tune_option: '{tune_option}'. "
                             "Choose from: all, first_n, last_n, head_only, norm_head, patch_embed")

        # ── Frozen text features ────────────────────────────────────────────
        with torch.no_grad():
            texts = tokenizer([f'a photo of a {name}.' for name in label_names])
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
        self.register_buffer('text_features', text_features.float())
        self.register_buffer('logit_scale', model.logit_scale.data.clone())
        self.num_classes = num_classes

    def forward(self, x):
        # NO torch.no_grad() — gradients must flow through trainable blocks
        features = self.visual(x).float()
        features = F.normalize(features, dim=-1)
        return self.logit_scale.exp() * features @ self.text_features.t()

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

class BiomedCLIPFedTPGClassifier(nn.Module):
    """FedTPG for BiomedCLIP.

    Instead of learning a fixed context vector (CoOp / PromptFL), a shared
    PromptTranslator (meta-net) *dynamically generates* n_ctx context tokens
    by attending over frozen class-name text features via Cross-Attention.
    The generated context is injected at the CoOp position in BiomedCLIP's
    PubMedBERT token embedding sequence:

        [CLS]  [ctx_1 ... ctx_n]  [class_tokens]  [SEP]

    Only the PromptTranslator is trainable; all CLIP components are frozen.
    Aggregation: FedAvg over PromptTranslator parameters.

    Adaptation notes vs. original FedTPG
    -------------------------------------
    * Original targets GPT-style CLIP (transformer.width = 512 == prompt_dim).
      BiomedCLIP uses PubMedBERT-base whose word-embedding dim is 768, so
      prompt_dim = ctx_dim (BERT embedding dim) != CLIP feature dim (512).
    * Visual-context injection requires internal ViT hook modifications; we
      skip it (cfg.DEPTH=0 means vis_ctx == text_ctx in the reference anyway).
    * class_text_features (512-d CLIP projections of *bare class names*,
      no "a photo of a" template) are used as the PromptTranslator
      conditioning input, faithful to paper §3.2 and official code.
    * d_ctx>1 deep-layer injection is silently capped at the first layer
      because BiomedCLIP BERT lacks per-layer context hooks; default d_ctx=1
      is unaffected.

    Hyper-parameters
    ----------------
    n_ctx  (int): context token length  (default 4, paper default)
    d_ctx  (int): prompt depth          (default 1 - one injected layer)
    depth  (int): self-attention layers in PromptTranslator (default 0)
    """

    def __init__(self, num_classes=8, n_ctx=4, d_ctx=1, depth=0,
                 label_names=None):
        super(BiomedCLIPFedTPGClassifier, self).__init__()
        if label_names is None:
            from datautil.prepare_data import ISIC_LABEL_NAMES
            label_names = ISIC_LABEL_NAMES
        assert len(label_names) == num_classes

        from network.prompt_translator import PromptTranslator

        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.full_biomedclip_params = sum(p.numel() for p in model.parameters())
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)

        # ---- Freeze BiomedCLIP backbone ----
        self.visual = model.visual
        self.text_transformer = model.text.transformer
        self.text_pooler = model.text.pooler
        self.text_proj = model.text.proj
        self.text_pad_id = model.text.config.pad_token_id
        self.register_buffer('logit_scale', model.logit_scale.data.clone())

        for p in self.visual.parameters():
            p.requires_grad = False
        for p in self.text_transformer.parameters():
            p.requires_grad = False
        for p in self.text_pooler.parameters():
            p.requires_grad = False
        for p in self.text_proj.parameters():
            p.requires_grad = False

        # ---- Embedding dimensions ----
        word_emb = self.text_transformer.embeddings.word_embeddings
        ctx_dim = word_emb.weight.shape[1]   # BERT embedding dim (e.g. 768)
        feat_dim = BIOMEDCLIP_FEAT_DIM       # CLIP projected feature dim (512)

        # ---- PromptTranslator (only trainable component) ----
        self.meta_net = PromptTranslator(
            prompt_len=n_ctx,
            prompt_depth=d_ctx,
            prompt_dim=ctx_dim,
            depth=depth,
            textemb_dim=feat_dim,
        )
        self.n_ctx = n_ctx
        self.d_ctx = d_ctx
        self.num_classes = num_classes

        # ---- Pre-compute frozen class-name CLIP text features ----
        # Paper (§3.2): T = {Etext(cj)}^n_{j=1} — embeddings of *bare class names*.
        # Official code: prompts_ = classnames (no "a photo of a" template).
        # Using bare class names is intentional and faithful to the paper.
        tokenized_cls = tokenizer(label_names)
        with torch.no_grad():
            tf = model.encode_text(tokenized_cls)
            tf = F.normalize(tf, dim=-1)
        self.register_buffer('class_text_features', tf)   # (C, 512), frozen

        if d_ctx > 1:
            import warnings
            warnings.warn(
                f"FedTPG: d_ctx={d_ctx} > 1 requested, but BiomedCLIP's BERT "
                "architecture does not support deep per-layer context injection. "
                "Only the first layer (text_ctx[0]) will be injected into token "
                "embeddings; deeper layers are silently ignored. Set d_ctx=1 to "
                "suppress this warning.",
                stacklevel=2,
            )

        # ---- Token prefix / suffix for CoOp-style injection ----
        # Sequence: [CLS] [X * n_ctx] [class_tokens] [SEP] [PAD...]
        placeholder = ' '.join(['X'] * n_ctx)
        prompts = [f'{placeholder} {name}.' for name in label_names]
        tok_ids = tokenizer(prompts)
        with torch.no_grad():
            embedding = word_emb(tok_ids)        # (C, seq_len, ctx_dim)

        self.register_buffer('token_prefix', embedding[:, :1, :])
        self.register_buffer('token_suffix', embedding[:, 1 + n_ctx:, :])
        self.register_buffer('tokenized_prompts', tok_ids)

    def _build_prompts(self, ctx):
        """ctx: (n_ctx, ctx_dim) -> (num_classes, seq_len, ctx_dim)."""
        ctx_exp = ctx.unsqueeze(0).expand(self.num_classes, -1, -1)
        return torch.cat([self.token_prefix, ctx_exp, self.token_suffix], dim=1)

    def _encode_text(self):
        # class_text_features: (C, 512) -> (1, C, 512) for PromptTranslator
        text_ctx, _ = self.meta_net(self.class_text_features.unsqueeze(0))
        ctx = text_ctx[0]   # (n_ctx, ctx_dim) - first depth level

        prompts = self._build_prompts(ctx)
        attn_mask = (self.tokenized_prompts != self.text_pad_id).long()
        out = self.text_transformer(inputs_embeds=prompts,
                                    attention_mask=attn_mask)
        pooled = self.text_pooler(out, attn_mask)
        return self.text_proj(pooled)   # (C, 512)

    def forward(self, x):
        with torch.no_grad():
            image_features = self.visual(x).float()
        text_features = self._encode_text()
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        return self.logit_scale.exp() * image_features @ text_features.t()

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x).float()
        return [F.normalize(features, dim=-1)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x).float()
        return F.normalize(features, dim=-1)
