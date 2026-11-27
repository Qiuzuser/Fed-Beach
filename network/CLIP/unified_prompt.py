"""Shallow text prompts through each frozen CLIP's native text forward.

The embedding hook replaces only the raw word embeddings. Native positional
and type embeddings, attention masks, pooling and projection run exactly once.
"""
from collections import OrderedDict
import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from network.common.trip_routing import cluster_tokens, match_experts
from network.CLIP.unified_classifier import SharedClassifierMixin, dual_classification_loss
from util.clip.protocol import spec_for, seed_for, cpu_snapshot


class UnifiedPromptCLIP(SharedClassifierMixin, nn.Module):
    def __init__(self, backbone, tokenizer, args):
        super().__init__()
        self.backbone = backbone.float().requires_grad_(False)
        self.backbone_name, self.method = args.backbone, args.alg
        self.reference_params = sum(p.numel() for p in backbone.parameters())
        self.initial_logit_scale = float(backbone.logit_scale.detach())
        self.n_ctx, self.rank, self.experts = args.prompt_tokens, args.pgp_rank, args.trip_experts
        self.seed = args.seed
        self.text_chunk = args.prompt_text_chunk
        self.capacity_train, self.capacity_infer = args.trip_capacity_train, args.trip_capacity_infer
        self.cluster_iters = args.trip_cluster_iters
        self.personal = True
        self._route_cache = OrderedDict()
        spec = spec_for(args)
        self.num_classes = len(spec['classes'])
        self.register_buffer('class_tokens', tokenizer([spec['template'].format(class_name=c) for c in spec['class_names']]))
        self.register_buffer('reference_features', torch.empty(0))

        # Insert explicit placeholder IDs; do not assume that a repeated phrase
        # always tokenizes into the requested number of context positions.
        class_ids = tokenizer([f'{name}.' for name in spec['class_names']])
        placeholder = tokenizer(['X'])
        pad = self.pad_token_id
        lengths = (class_ids != pad).sum(-1)
        if class_ids.shape != (self.num_classes, 256 if args.backbone == 'biomedclip' else 77):
            raise ValueError('Prompt must retain the backbone native text length')
        if int((placeholder != pad).sum()) != 3 or (lengths+self.n_ctx > class_ids.shape[1]).any():
            raise ValueError('Prompt insertion would truncate a class name or end token')
        ids = torch.full_like(class_ids, pad)
        ids[:, :1] = class_ids[:, :1]
        ids[:, 1:1+self.n_ctx] = placeholder[0, 1]
        ids[:, 1+self.n_ctx:] = class_ids[:, 1:class_ids.shape[1]-self.n_ctx]
        self.register_buffer('prompt_token_ids', ids)
        with torch.no_grad():
            embeddings = self.word_embedding(ids)
        self.register_buffer('token_prefix', embeddings[:, :1].detach().clone())
        self.register_buffer('token_suffix', embeddings[:, 1+self.n_ctx:].detach().clone())
        self.width = embeddings.shape[-1]

        init = torch.Generator().manual_seed(seed_for(args.seed, 'text_prompt_init'))
        def normal(shape):
            return torch.empty(shape).normal_(std=.02, generator=init)
        if self.method == 'promptfl':
            self.ctx = nn.Parameter(normal((self.n_ctx, self.width)))
        elif self.method == 'promptfolio':
            self.ctx_global = nn.Parameter(normal((self.n_ctx, self.width)))
            self.ctx_local = nn.Parameter(normal((self.n_ctx, self.width)))
            self.folio_theta = args.folio_theta
        elif self.method == 'fedpgp':
            self.sigma = nn.Parameter(normal((self.n_ctx, self.width)))
            self.U = nn.Parameter(normal((self.n_ctx, self.rank)))
            self.V = nn.Parameter(normal((self.rank, self.width)))
        elif self.method == 'tripclip':
            self.ctx = nn.Parameter(normal((self.experts, self.n_ctx, self.width)))
            visual_width = (backbone.visual.trunk.embed_dim if args.backbone == 'biomedclip'
                            else backbone.visual.class_embedding.numel())
            if self.experts > visual_width:
                raise ValueError('Orthogonal routing keys require experts <= vision width')
            keys = torch.empty(self.experts, visual_width)
            nn.init.orthogonal_(keys, generator=torch.Generator().manual_seed(seed_for(args.seed, 'trip_keys')))
            self.register_buffer('route_keys', keys)
        else:
            raise ValueError('Unsupported unified Prompt method')
        self.train(False)
        self.init_classifier(getattr(args, 'classifier_head', False), args.seed,
                             args.backbone, getattr(args, 'dataset', 'isic'))
        self.train(False)

    @property
    def word_embedding(self):
        return (self.backbone.text.transformer.embeddings.word_embeddings if self.backbone_name == 'biomedclip'
                else self.backbone.token_embedding)

    @property
    def pad_token_id(self):
        return self.backbone.text.config.pad_token_id if self.backbone_name == 'biomedclip' else 0

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # Disable frozen dropout while keeping text autograd.
        return self

    def _encode_embeddings(self, embeddings, token_ids):
        handle = self.word_embedding.register_forward_hook(lambda _module, _inputs, _output: embeddings)
        try:
            return self.backbone.encode_text(token_ids, normalize=True)
        finally:
            handle.remove()

    def encode_context(self, contexts):
        if contexts.ndim == 2:
            prompts = torch.cat((self.token_prefix, contexts[None].expand(self.num_classes, -1, -1), self.token_suffix), dim=1)
            return self._encode_embeddings(prompts, self.prompt_token_ids)
        if contexts.ndim != 3:
            raise ValueError('Context must be shared [L,D] or image-specific [B,L,D]')
        count = len(contexts)
        prompts = torch.cat((self.token_prefix[None].expand(count, -1, -1, -1),
                             contexts[:, None].expand(-1, self.num_classes, -1, -1),
                             self.token_suffix[None].expand(count, -1, -1, -1)), dim=2).flatten(0, 1)
        ids = self.prompt_token_ids.repeat(count, 1)
        features = []
        for start in range(0, len(prompts), self.text_chunk):
            chunk, tokens = prompts[start:start+self.text_chunk], ids[start:start+self.text_chunk]
            if self.training and torch.is_grad_enabled():
                value = checkpoint(self._encode_embeddings, chunk, tokens, use_reentrant=False,
                                   preserve_rng_state=False)
            else:
                value = self._encode_embeddings(chunk, tokens)
            features.append(value)
        return torch.cat(features).reshape(count, self.num_classes, -1)

    @torch.no_grad()
    def reference_text(self):
        if not self.reference_features.numel():
            self.reference_features = self.backbone.encode_text(self.class_tokens, normalize=True).detach()
        return self.reference_features

    @torch.no_grad()
    def image_features(self, images, return_tokens=False):
        if not return_tokens:
            return self.backbone.encode_image(images, normalize=True), None
        # Capture the native final-block output without reimplementing either
        # backbone's vision embedding, normalization or pooling path.
        target = (self.backbone.visual.trunk.blocks[-1] if self.backbone_name == 'biomedclip'
                  else self.backbone.visual.transformer)
        captured = []
        handle = target.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
        try:
            features = self.backbone.encode_image(images, normalize=True)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError('Expected exactly one native vision-token output')
        tokens = captured[0]
        if tokens.ndim != 3 or tokens.shape[0] != len(images) or tokens.shape[-1] != self.route_keys.shape[-1]:
            raise ValueError('TRIP requires batch-first final vision tokens, before final norm/projection')
        return features, tokens

    @torch.no_grad()
    def route(self, tokens):
        capacity = self.capacity_train if self.training else self.capacity_infer
        keys = self.route_keys.detach().float().cpu()
        key_hash = hashlib.sha256(keys.numpy().tobytes()).digest()
        weights = []
        for image in tokens.detach().float().cpu():
            key = (key_hash, capacity, self.seed, self.cluster_iters,
                   hashlib.sha256(image.contiguous().numpy().tobytes()).digest())
            weight = self._route_cache.get(key)
            if weight is None:
                _, centroids, counts, _ = cluster_tokens(image, self.experts, capacity,
                                                        self.seed, self.cluster_iters)
                weight = match_experts(centroids, keys, counts)
                self._route_cache[key] = weight
                if len(self._route_cache) > 4096:
                    self._route_cache.popitem(last=False)
            else:
                self._route_cache.move_to_end(key)
            weights.append(weight)
        return torch.stack(weights).to(tokens.device)

    def forward(self, images, return_aux=False, return_branches=False):
        if return_aux and return_branches:
            raise ValueError('Request either auxiliary features or separate classification logits')
        if images.dtype != torch.float32:
            raise ValueError('Unified Prompt CLIP expects FP32 inputs')
        visual, tokens = self.image_features(images, self.method == 'tripclip')
        aux = {}
        if self.method == 'tripclip':
            weights = self.route(tokens)
            contexts = torch.einsum('bm,mld->bld', weights, self.ctx)
            text = self.encode_context(contexts)
            logits = self.backbone.logit_scale.exp() * (visual[:, None] * text).sum(-1)
            aux['routing_weights'] = weights
        elif self.method == 'promptfolio':
            text = self.encode_context(self.ctx_global)
            if self.personal:
                # Paper Eq. (9), released CustomCLIP.forward: normalize each
                # branch, then mix features without normalizing the mixture.
                local = self.encode_context(self.ctx_local)
                text = (1-self.folio_theta)*text + self.folio_theta*local
            logits = self.backbone.logit_scale.exp() * visual @ text.T
        else:
            context = self.ctx if self.method == 'promptfl' else self.sigma + (self.U@self.V if self.personal else 0)
            text = self.encode_context(context)
            logits = self.backbone.logit_scale.exp() * visual @ text.T
        if return_aux:
            aux.update(image_features=visual, text_features=text)
            if self.classifier_head is not None:
                aux['classifier_logits'] = self.classifier_head(visual)
            return logits, aux
        return self.classification_output(logits, visual, return_branches)

    def training_objective(self, images, labels, args):
        if self.method == 'promptfolio' and not self.personal:
            raise RuntimeError('PromptFolio training must use both prompt branches')
        logits, aux = self(images, return_aux=True)
        ce = F.cross_entropy(logits, labels, weight=None, reduction='mean', label_smoothing=0.)
        zero = ce.new_zeros(())
        contrast = anchor = kl = regularization = zero
        if self.method == 'fedpgp':
            if not self.personal:
                raise RuntimeError('FedPGP training must use the personal branch')
            shared = self.encode_context(self.sigma)
            scores = torch.stack((F.cosine_similarity(self.reference_text(), shared),
                                  F.cosine_similarity(shared, aux['text_features'])), dim=1)/args.pgp_temperature
            contrast = F.cross_entropy(scores, torch.zeros(self.num_classes, device=images.device, dtype=torch.long))
            regularization = args.pgp_mu * contrast
        elif self.method == 'tripclip':
            with torch.no_grad():
                teacher = self.backbone.logit_scale.exp() * aux['image_features'] @ self.reference_text().T
                log_teacher = F.log_softmax(teacher, dim=-1)
                probability = log_teacher.exp()
            log_student = F.log_softmax(logits, dim=-1)
            anchor = -(probability*log_student).sum(-1).mean()
            kl = (probability*(log_teacher-log_student)).sum(-1).mean()
            regularization = args.trip_alpha * anchor
        parts = {'classification':ce, 'contrastive':contrast, 'debias_ce':anchor,
                 'debias_kl':kl, 'regularization':regularization}
        if self.classifier_head is not None:
            classification, dual_parts = dual_classification_loss(logits, aux['classifier_logits'], labels)
            parts.update(dual_parts)
        else:
            classification = ce
        total = classification + regularization
        parts['total'] = total
        return total, parts

    def auxiliary_state_dict(self):
        return cpu_snapshot({'reference_features':self.reference_features,
                             **({'route_keys':self.route_keys} if self.method == 'tripclip' else {})})

    @torch.no_grad()
    def load_auxiliary_state_dict(self, state):
        expected = {'reference_features'} | ({'route_keys'} if self.method == 'tripclip' else set())
        if set(state) != expected:
            raise ValueError('Missing Prompt reference or routing state')
        reference = state['reference_features']
        if reference.numel() and (reference.ndim != 2 or len(reference) != self.num_classes or not torch.isfinite(reference).all()):
            raise ValueError('Invalid frozen reference text features')
        if self.method == 'tripclip' and not torch.equal(state['route_keys'].cpu(), self.route_keys.cpu()):
            raise ValueError('TRIP fixed routing keys / expert identities changed')
        self.reference_features = reference.to(self.class_tokens.device).clone()
        self._route_cache.clear()
