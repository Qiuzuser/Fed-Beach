"""TRIP text-prompt experts for BiomedCLIP, with a fixed token-level router.

Reference: Gong et al., TRIP, arXiv:2504.21063; official source commit
7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc. See docs/CLIP_TRIP.md for adaptations.
"""
from collections import OrderedDict
import hashlib
import math

import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint

from network.models import BiomedCLIPPromptClassifier

# Official nets/imagenet_templates.py: average RAW features, then normalize.
TEACHER_TEMPLATES = (
    'a photo of a {}.', 'a bad photo of a {}.', 'a photo of many {}.',
    'a sculpture of a {}.', 'a photo of the hard to see {}.',
    'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.',
    'a bad photo of the {}.', 'a cropped photo of the {}.', 'a tattoo of a {}.',
    'the embroidered {}.', 'a photo of a hard to see {}.', 'a bright photo of a {}.',
    'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.',
    'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.',
    'a photo of the cool {}.', 'a close-up photo of a {}.',
    'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.',
    'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.',
    'a cropped photo of a {}.', 'a plastic {}.', 'a photo of the dirty {}.',
    'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.',
    'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.',
    'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.',
    'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.',
    'a doodle of the {}.', 'a origami {}.', 'a low resolution photo of a {}.',
    'the toy {}.', 'a rendition of the {}.', 'a photo of the clean {}.',
    'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.',
    'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.',
    'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.',
    'itap of the {}.',
)


def capacity_assignment(distances, lambdas, capacities):
    """Keep the lowest-cost tokens up to each preferred cluster's capacity."""
    costs, preferred = (distances + lambdas.unsqueeze(0)).min(dim=1)
    order = torch.argsort(costs, stable=True)
    assignments = torch.full_like(preferred, -1)
    for cluster in range(distances.shape[1]):
        candidates = order[preferred[order] == cluster][:int(capacities[cluster])]
        assignments[candidates] = cluster
    return assignments


@torch.no_grad()
def cluster_tokens(tokens, experts, capacity=1., seed=0, max_iters=100, eta=1e-4, tol=1e-4):
    """Official capacity-constrained Lagrangian k-means, in CPU FP32.

    A local RNG gives each image repeatable routing, independent of batches,
    client order and evaluation frequency. Overflow tokens remain unassigned.
    """
    tokens = tokens.detach().to(device='cpu', dtype=torch.float32)
    if tokens.ndim != 2 or not 1 <= experts <= len(tokens):
        raise ValueError('TRIP requires at least one token per expert')
    if not torch.isfinite(tokens).all() or not math.isfinite(capacity) or capacity < 1:
        raise ValueError('TRIP tokens must be finite and capacity at least one')
    if max_iters < 1:
        raise ValueError('TRIP clustering requires at least one iteration')
    generator = torch.Generator().manual_seed(seed)
    centroids = tokens[torch.randperm(len(tokens), generator=generator)[:experts]].clone()
    capacities = torch.full((experts,), int((len(tokens) // experts) * capacity), dtype=torch.long)
    capacities[:len(tokens) % experts] += 1
    lambdas = torch.zeros(experts)
    for _ in range(max_iters):
        distances = torch.cdist(tokens, centroids)
        assignments = capacity_assignment(distances, lambdas, capacities)
        counts = torch.bincount(assignments[assignments >= 0], minlength=experts).float()
        lambdas += eta * (counts - capacities.float())
        updated = torch.zeros_like(centroids)
        for cluster in range(experts):
            selected = tokens[assignments == cluster]
            if len(selected):
                updated[cluster] = selected.mean(dim=0)
            else:
                updated[cluster] = tokens[distances.min(dim=1).values.argmax()]
                lambdas[cluster] = 0.
        # Preserve the official stopping/return convention.
        if torch.norm(updated - centroids, dim=1).mean() < tol:
            break
        centroids = updated
    return assignments, centroids, counts, lambdas


@torch.no_grad()
def match_experts(centroids, keys, counts):
    """One-to-one Hungarian matching to static keys; normalize retained counts."""
    keys = keys.detach().to(device='cpu', dtype=torch.float32)
    if keys.shape != centroids.shape or not torch.isfinite(keys).all():
        raise ValueError('TRIP keys must be finite and match centroid shape')
    if counts.sum() <= 0:
        raise ValueError('TRIP routing discarded every token')
    costs = -(F.normalize(centroids, dim=-1) @ F.normalize(keys, dim=-1).t())
    rows, columns = linear_sum_assignment(costs.numpy())
    weights = torch.zeros(len(keys), dtype=torch.float32)
    weights[torch.as_tensor(columns)] = counts[torch.as_tensor(rows)] / counts.sum()
    return weights


class BiomedCLIPTRIPClassifier(BiomedCLIPPromptClassifier):
    """Only ctx[M,L,D] is trainable; keys and both CLIP encoders stay frozen."""
    def __init__(self, num_classes=8, label_names=None, n_ctx=4, experts=4,
                 capacity_train=1., capacity_infer=2., seed=0, text_chunk=8,
                 cluster_iters=100, route_cache_size=4096):
        super().__init__(num_classes=num_classes, n_ctx=n_ctx, label_names=label_names)
        if not 1 <= experts <= self.visual.trunk.embed_dim:
            raise ValueError('expert count must not exceed visual key dimension')
        if text_chunk < 1 or cluster_iters < 1 or route_cache_size < 0:
            raise ValueError('invalid TRIP chunk, clustering or cache size')
        if any(not math.isfinite(c) or c < 1 for c in (capacity_train, capacity_infer)):
            raise ValueError('TRIP capacity factors must be finite and at least one')
        self.num_experts = experts
        # One bank provides distinct storage for each expert. The published
        # ParameterList wraps the same tensor repeatedly, unintentionally aliasing it.
        self.ctx = nn.Parameter(torch.empty(experts, self.n_ctx, self.ctx.shape[-1]))
        nn.init.normal_(self.ctx, std=.02)
        keys = torch.empty(experts, self.visual.trunk.embed_dim)
        nn.init.orthogonal_(keys, generator=torch.Generator().manual_seed(seed))
        self.register_buffer('route_keys', keys)
        self.capacity_train, self.capacity_infer = capacity_train, capacity_infer
        self.route_seed, self.cluster_iters = seed, cluster_iters
        self.text_chunk, self.route_cache_size = text_chunk, route_cache_size
        self._route_cache = OrderedDict()
        self._teacher_cache = {}
        self.register_buffer('teacher_features', torch.empty(0))
        self._refresh_teacher()

    def set_class_labels(self, label_names):
        super().set_class_labels(label_names)
        if hasattr(self, 'teacher_features'):
            self._refresh_teacher()
        return self

    def _encode_embeddings(self, prompts, token_ids):
        mask = (token_ids != self.text_pad_id).long()
        # Right-padding is fully masked in BERT. Removing it reduces the cost
        # of per-image/per-class text passes without changing valid positions.
        length = int(mask.sum(dim=1).max())
        mask, prompts = mask[:, :length], prompts[:, :length]
        encoded = self.text_transformer(inputs_embeds=prompts, attention_mask=mask)
        return self.text_proj(self.text_pooler(encoded, mask))

    @torch.no_grad()
    def _refresh_teacher(self):
        cached = self._teacher_cache.get(self.label_names)
        if cached is None:
            texts = [template.format(label) for template in TEACHER_TEMPLATES for label in self.label_names]
            outputs = []
            # Keep the frozen template ensemble in FP32 independently of a
            # caller's autocast context. It is recomputed only for new labels.
            with torch.autocast(device_type=self.ctx.device.type, enabled=False):
                for start in range(0, len(texts), 16):
                    ids = self._prompt_tokenizer(texts[start:start + 16]).to(self.ctx.device)
                    embeddings = self.text_transformer.embeddings.word_embeddings(ids)
                    outputs.append(self._encode_embeddings(embeddings, ids).float())
            raw = torch.cat(outputs).reshape(len(TEACHER_TEMPLATES), self.num_classes, -1).mean(0)
            cached = F.normalize(raw, dim=-1).cpu()
            self._teacher_cache[self.label_names] = cached
        self.teacher_features = cached.to(self.ctx.device)

    @torch.no_grad()
    def encode_image_tokens(self, images):
        trunk = self.visual.trunk
        tokens = trunk.patch_embed(images)
        tokens = trunk._pos_embed(tokens)
        tokens = trunk.norm_pre(trunk.patch_drop(tokens))
        tokens = trunk.blocks(tokens)
        # Official routing includes CLS as well as patch tokens, before the
        # final vision normalization/projection (197 tokens for ViT-B/16).
        features = self.visual.head(trunk.forward_head(trunk.norm(tokens)))
        return F.normalize(features.float(), dim=-1), tokens

    @torch.no_grad()
    def route(self, tokens):
        capacity = self.capacity_train if self.training else self.capacity_infer
        keys = self.route_keys.detach().float().cpu()
        key_digest = hashlib.sha256(keys.numpy().tobytes()).digest()
        weights = []
        for image_tokens in tokens.detach().float().cpu():
            cache_key = (key_digest, capacity, self.route_seed, self.cluster_iters,
                         hashlib.sha256(image_tokens.contiguous().numpy().tobytes()).digest())
            weight = self._route_cache.get(cache_key)
            if weight is None:
                _, centroids, counts, _ = cluster_tokens(
                    image_tokens, self.num_experts, capacity, self.route_seed, self.cluster_iters)
                weight = match_experts(centroids, keys, counts)
                if self.route_cache_size:
                    self._route_cache[cache_key] = weight
                    if len(self._route_cache) > self.route_cache_size:
                        self._route_cache.popitem(last=False)
            else:
                self._route_cache.move_to_end(cache_key)
            weights.append(weight)
        return torch.stack(weights).to(self.ctx.device)

    def _encode_contexts(self, contexts):
        batch = len(contexts)
        prompts = torch.cat((self.token_prefix.unsqueeze(0).expand(batch, -1, -1, -1),
                             contexts[:, None].expand(-1, self.num_classes, -1, -1),
                             self.token_suffix.unsqueeze(0).expand(batch, -1, -1, -1)), dim=2)
        prompts = prompts.flatten(0, 1)
        ids = self.tokenized_prompts.repeat(batch, 1)
        outputs = []
        for start in range(0, len(prompts), self.text_chunk):
            chunk, tokens = prompts[start:start + self.text_chunk], ids[start:start + self.text_chunk]
            if self.training and torch.is_grad_enabled():
                value = checkpoint(self._encode_embeddings, chunk, tokens, use_reentrant=False)
            else:
                value = self._encode_embeddings(chunk, tokens)
            outputs.append(value)
        return F.normalize(torch.cat(outputs).reshape(batch, self.num_classes, -1), dim=-1)

    def forward(self, images, return_teacher=False):
        image_features, tokens = self.encode_image_tokens(images)
        weights = self.route(tokens)
        contexts = (weights[:, :, None, None] * self.ctx[None]).sum(dim=1)
        text_features = self._encode_contexts(contexts)
        logits = self.logit_scale.exp() * (image_features[:, None] * text_features).sum(dim=-1)
        if return_teacher:
            with torch.no_grad():
                teacher = self.logit_scale.exp() * (image_features @ self.teacher_features.t())
            return logits, teacher, weights
        return logits
