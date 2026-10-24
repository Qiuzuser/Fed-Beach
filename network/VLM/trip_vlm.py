"""TRIP-LLaVA input experts, fixed routing and the requested reverse-KL anchor."""
from collections import OrderedDict
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from network.common.trip_routing import cluster_tokens, match_experts


class TRIPInputPrompts(nn.Module):
    def __init__(self, total_tokens, hidden_size, vision_dim, experts=4,
                 capacity_train=1., capacity_infer=2., seed=0,
                 cluster_iters=100, cache_size=4096):
        super().__init__()
        if not 1 <= experts <= vision_dim or total_tokens < 1 or total_tokens % experts:
            raise ValueError('TRIP total prompt budget must be divisible by the expert count')
        if any(not math.isfinite(c) or c < 1 for c in (capacity_train, capacity_infer)):
            raise ValueError('TRIP capacity factors must be finite and at least one')
        if cluster_iters < 1 or cache_size < 0:
            raise ValueError('Invalid TRIP clustering iterations or cache size')
        # Distinct expert storage, fixing the source ParameterList tensor alias.
        self.experts = nn.Parameter(torch.empty(experts, total_tokens // experts, hidden_size, dtype=torch.float32))
        nn.init.normal_(self.experts, std=.02)
        keys = torch.empty(experts, vision_dim, dtype=torch.float32)
        nn.init.orthogonal_(keys, generator=torch.Generator().manual_seed(seed))
        self.register_buffer('route_keys', keys)
        self.capacity_train, self.capacity_infer = capacity_train, capacity_infer
        self.seed, self.cluster_iters, self.cache_size = seed, cluster_iters, cache_size
        self._route_cache = OrderedDict()

    @torch.no_grad()
    def route(self, image_tokens, training=None):
        training = self.training if training is None else training
        capacity = self.capacity_train if training else self.capacity_infer
        keys = self.route_keys.detach().float().cpu()
        key_digest = hashlib.sha256(keys.numpy().tobytes()).digest()
        weights = []
        for tokens in image_tokens.detach().float().cpu():
            cache_key = (key_digest, capacity, self.seed, self.cluster_iters,
                         hashlib.sha256(tokens.contiguous().numpy().tobytes()).digest())
            weight = self._route_cache.get(cache_key)
            if weight is None:
                _, centroids, counts, _ = cluster_tokens(
                    tokens, len(keys), capacity, self.seed, self.cluster_iters)
                weight = match_experts(centroids, keys, counts)
                if self.cache_size:
                    self._route_cache[cache_key] = weight
                    if len(self._route_cache) > self.cache_size:
                        self._route_cache.popitem(last=False)
            else:
                self._route_cache.move_to_end(cache_key)
            weights.append(weight)
        return torch.stack(weights).to(self.experts.device)

    def forward(self, image_tokens, training=None):
        weights = self.route(image_tokens, training)
        return torch.einsum('bm,mld->bld', weights, self.experts), weights


def reverse_kl(student_logits, base_logits):
    """Image #3 specifies KL(prompt || frozen base), unlike original TRIP CE."""
    log_p = F.log_softmax(student_logits.float(), dim=-1)
    log_q = F.log_softmax(base_logits.detach().float(), dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1).mean()


def _answer_hidden(hf_model, prepared):
    embeds, mask, labels = prepared
    selected = labels[:, 1:].ne(-100) & mask[:, 1:].bool()
    if not selected.any(dim=1).all():
        raise ValueError('TRIP requires at least one supervised answer token per example')
    output = hf_model.model(inputs_embeds=embeds, attention_mask=mask,
                            use_cache=False, return_dict=True)
    # Select the position that predicts each answer token, not the answer token
    # itself. Images, instructions, prompts, questions and padding never enter KL.
    return output.last_hidden_state[:, :-1][selected], labels[:, 1:][selected]


def trip_vqa_objective(hf_model, prompted, base, coefficient=1., chunk_tokens=128):
    """CE(answer) + lambda KL(prompt || base), conditioned on the same y_<t.

    The frozen no-prompt teacher uses the same image/question and causal answer
    prefixes. Answer positions are aligned by masks, not by absolute positions
    (which differ by the inserted prompt length).
    """
    if not math.isfinite(coefficient) or coefficient < 0 or chunk_tokens < 1:
        raise ValueError('Invalid TRIP anchor coefficient or loss chunk size')
    student_hidden, targets = _answer_hidden(hf_model, prompted)
    with torch.no_grad():
        base_hidden, base_targets = _answer_hidden(hf_model, base)
    if not torch.equal(targets, base_targets):
        raise ValueError('TRIP student and teacher answer tokens differ')

    def token_losses(student, teacher, target):
        logits = hf_model.lm_head(student).float()
        with torch.no_grad():
            base_logits = hf_model.lm_head(teacher).float()
        return torch.stack((F.cross_entropy(logits, target), reverse_kl(logits, base_logits)))

    losses = student_hidden.new_zeros(2, dtype=torch.float32)
    for start in range(0, len(targets), chunk_tokens):
        stop = start + chunk_tokens
        values = (student_hidden[start:stop], base_hidden[start:stop], targets[start:stop])
        # Recompute small vocabulary chunks at backward time instead of keeping
        # batch * image_sequence * vocabulary logits alive for two 7B passes.
        if torch.is_grad_enabled() and student_hidden.requires_grad:
            part = checkpoint(token_losses, *values, use_reentrant=False)
        else:
            part = token_losses(*values)
        losses = losses + part * len(values[2]) / len(targets)
    task, anchor = losses.unbind()
    return dict(task_loss=task, anchor_loss=anchor,
                weighted_regularization=coefficient * anchor,
                total_loss=task + coefficient * anchor)
