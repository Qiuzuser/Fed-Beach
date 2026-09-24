"""FedPGP input-prompt decomposition and explicit causal-VQA loss adaptation."""
import torch
from torch import nn
from torch.nn import functional as F


class FedPGPInputPrompt(nn.Module):
    def __init__(self, n_tokens, hidden_size, rank=4, device=None):
        super().__init__()
        if min(n_tokens, hidden_size, rank) < 1:
            raise ValueError('FedPGP prompt dimensions must be positive')
        # Official generic N=1 context. Both private factors are nonzero at init.
        self.U = nn.Parameter(torch.empty(n_tokens, rank, device=device, dtype=torch.float32))
        self.V = nn.Parameter(torch.empty(rank, hidden_size, device=device, dtype=torch.float32))
        self.sigma = nn.Parameter(torch.empty(n_tokens, hidden_size, device=device, dtype=torch.float32))
        for p in (self.U, self.V, self.sigma):
            nn.init.normal_(p, std=.02)

    def forward(self, global_only=False):
        return self.sigma if global_only else self.sigma + self.U @ self.V


def insert_after_image(prompt, input_ids, original_mask, embeds, mask, labels, image_token=-200):
    """Insert soft tokens after the single expanded image, preserving right padding.

    LLaVA replaces one image marker with its projected patch sequence. Infer
    that sequence length from the valid lengths before/after preparation.
    """
    prompt = prompt.to(device=embeds.device, dtype=embeds.dtype)
    if prompt.ndim == 2:
        prompt = prompt.unsqueeze(0).expand(embeds.shape[0], -1, -1)
    if prompt.ndim != 3 or prompt.shape[0] != embeds.shape[0] or prompt.shape[2] != embeds.shape[2]:
        raise ValueError('Input prompt must have shape (tokens, hidden) or (batch, tokens, hidden)')
    n_prompt = prompt.shape[1]
    rows, masks, targets = [], [], []
    for ids, old_mask, row, row_mask, target, context in zip(input_ids, original_mask, embeds, mask, labels, prompt):
        positions = (ids == image_token).nonzero(as_tuple=False).flatten()
        if positions.numel() != 1:
            raise ValueError('Input-prompt VQA requires exactly one image marker per example')
        original_length, length = int(old_mask.sum()), int(row_mask.sum())
        image_length = length - original_length + 1
        cut = int(positions[0]) + image_length
        if image_length < 1 or not 0 < cut <= length:
            raise ValueError('Invalid expanded image span for input prompt')
        rows.append(torch.cat((row[:cut], context, row[cut:])))
        masks.append(torch.cat((row_mask[:cut], row_mask.new_ones(n_prompt), row_mask[cut:])))
        targets.append(torch.cat((target[:cut], target.new_full((n_prompt,), -100), target[cut:])))
    return torch.stack(rows), torch.stack(masks), torch.stack(targets)


def contrastive_loss(anchor, shared, personal, temperature=.5):
    """Official CE([cos(anchor, shared), cos(shared, personal)] / temp, 0)."""
    positive = F.cosine_similarity(anchor.detach().float(), shared.float(), dim=-1)
    negative = F.cosine_similarity(shared.float(), personal.float(), dim=-1)
    logits = torch.stack((positive, negative), dim=-1) / temperature
    return F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device))


def _context_boundaries(labels, mask):
    supervised = labels.ne(-100) & mask.bool()
    if not supervised.any(dim=1).all():
        raise ValueError('FedPGP training requires at least one answer token per example')
    boundaries = supervised.long().argmax(dim=1) - 1
    if (boundaries < 0).any():
        raise ValueError('FedPGP requires input context before the supervised answer')
    return boundaries


def _context_features(hf_model, prepared):
    embeds, mask, labels = prepared
    boundaries = _context_boundaries(labels, mask)
    # Global/reference representations never consume gold answer embeddings.
    contexts = [row[:int(end) + 1] for row, end in zip(embeds, boundaries)]
    contexts = nn.utils.rnn.pad_sequence(contexts, batch_first=True)
    attention = torch.arange(contexts.shape[1], device=mask.device)[None] <= boundaries[:, None]
    output = hf_model.model(inputs_embeds=contexts, attention_mask=attention,
                            use_cache=False, return_dict=True)
    return output.last_hidden_state[torch.arange(len(boundaries), device=mask.device), boundaries]


def fedpgp_vqa_objective(hf_model, personal, shared, reference, mu=1., temperature=.5):
    """Personal answer CE + FedPGP contrast on the last pre-answer hidden state.

    Frozen LLaVA without soft tokens supplies the reference. This representation
    choice is the documented VQA adaptation, not an original FedPGP CLIP feature.
    """
    embeds, mask, labels = personal
    boundary = _context_boundaries(labels, mask)
    output = hf_model.model(inputs_embeds=embeds, attention_mask=mask,
                            use_cache=False, return_dict=True)
    hidden = output.last_hidden_state
    features = hidden[torch.arange(len(boundary), device=mask.device), boundary]
    logits = hf_model.lm_head(hidden)
    task = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)
    shared_features = _context_features(hf_model, shared)
    with torch.no_grad():
        anchor = _context_features(hf_model, reference)
    contrast = contrastive_loss(anchor, shared_features, features, temperature)
    weighted = mu * contrast
    return dict(task_loss=task, contrastive_loss=contrast,
                weighted_regularization=weighted, total_loss=task + weighted)
