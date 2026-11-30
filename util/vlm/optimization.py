"""Shared AdamW recipe and local-epoch schedule for the current VLM methods."""
import math

import torch


REFERENCE_LR = 1e-4
BETAS = (.9, .98)
EPS = 1e-8
WEIGHT_DECAY = .01
WARMUP_RATIO = .1


def weight_decay_for(name):
    """Exempt biases and LayerNorm/RMSNorm weights, including the CLIP tower."""
    parts = name.lower().split('.')
    if parts[-1] == 'bias' or (len(parts) > 1 and parts[-1] == 'weight' and 'norm' in parts[-2]):
        return 0.
    return WEIGHT_DECAY


def adamw(parameters, lr, projector_lr=None):
    groups = {}
    for name, parameter in parameters.items():
        projector = 'mm_projector.' in name
        rate = projector_lr if projector and projector_lr is not None else lr
        decay = weight_decay_for(name)
        group = groups.setdefault((projector, decay), {
            'params': [], 'lr': rate, 'reference_lr': rate, 'weight_decay': decay})
        group['params'].append(parameter)
    return torch.optim.AdamW(list(groups.values()), betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)


def schedule_scale(step, total, warmup_ratio=WARMUP_RATIO):
    """Linear warmup and decay, with step zero at each local training start."""
    if total < 1 or step < 0 or not math.isfinite(warmup_ratio) or not 0 <= warmup_ratio < 1:
        raise ValueError('Invalid local VLM learning-rate schedule')
    warmup = int(total * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    return max(0., (total - step) / max(1, total - warmup))


def round_schedule_scale(cumulative_steps, completed_rounds, steps_per_round):
    # Cumulative steps remain an efficiency/checkpoint counter, not scheduler state.
    local_step = cumulative_steps - completed_rounds * steps_per_round
    if not 0 <= local_step < steps_per_round:
        raise ValueError('VLM optimizer step is outside the current local epoch')
    return schedule_scale(local_step, steps_per_round)
