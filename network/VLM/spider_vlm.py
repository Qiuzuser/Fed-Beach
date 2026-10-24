"""SPIDER's released elementwise importance allocation, with FP32 masters.

Reference: WenkeHuang/SPIDER@197c934, Code/train/SPIDER.py.
The immutable anchor is the initial pretrained checkpoint, never a round model.
"""
import torch
from torch import nn

from network.VLM.selective_vlm import select_blocks, training_mode, is_projector


def select_last_blocks(model, count=2):
    layers = len(model.hf_model.model.layers)
    if type(count) is not int or not 1 <= count <= layers:
        raise ValueError('SPIDER candidate count must be within the decoder depth')
    selected = tuple(range(layers - count, layers))
    select_blocks(model, selected)
    return selected


def importance(value):
    """Source abs -> sample-standardization -> sigmoid, per parameter tensor.

    Fix the source's undefined std for nonzero constants/singletons (e.g.
    pretrained RMSNorm): zero standardized deviation gives importance 0.5.
    Preserve its special all-zero -> zero behavior.
    """
    value = value.detach().float().abs()
    if not torch.isfinite(value).all():
        raise FloatingPointError('Nonfinite SPIDER importance input')
    if not value.any():
        return torch.zeros_like(value)
    std = value.std() if value.numel() > 1 else value.new_zeros(())
    if std == 0:
        return torch.full_like(value, .5)
    return ((value - value.mean()) / std).sigmoid()


def selection_mask(general, specialized):
    """Source Eq.7+8: strict G>I, positive-mean rescaling, cap at one."""
    keep = specialized > general
    mask = torch.zeros_like(general)
    mask[keep] = specialized[keep] / (general[keep] + specialized[keep])
    if keep.any():
        mask.div_(mask[keep].mean()).clamp_(max=1.)
    return mask


class SpiderAdamW:
    """AdamW then anchor blending at EVERY update, including the projector.

    Forward weights stay BF16; the master weights, Adam moments, anchor ranks
    and signed gradient sums stay FP32, as in the source DeepSpeed update.
    The source sums signed clipped gradients (no 0.85 EMA).
    """
    def __init__(self, model, anchor, *, lr=2e-4, projector_lr=2e-5,
                 betas=(.9, .999), eps=1e-8, weight_decay=0., max_grad_norm=1.):
        self.params = {n: p for n, p in model.hf_model.named_parameters() if p.requires_grad}
        if self.params.keys() != anchor.keys():
            raise ValueError('SPIDER anchor/candidate parameter sets differ')
        self.anchor, self.ranks, self.masters, self.grad_sums = {}, {}, {}, {}
        self.max_grad_norm = max_grad_norm
        groups = {}
        for name, p in self.params.items():
            if anchor[name].shape != p.shape:
                raise ValueError('SPIDER anchor shape mismatch: ' + name)
            self.anchor[name] = anchor[name].detach().to(device=p.device, dtype=torch.float32, copy=True)
            self.ranks[name] = importance(self.anchor[name])
            self.masters[name] = nn.Parameter(p.detach().float().clone())
            self.grad_sums[name] = torch.zeros_like(self.masters[name])
            # LLaVATrainer excludes normalization weights and biases from decay.
            decay = 0. if 'norm' in name.lower() or name.endswith('.bias') else weight_decay
            rate = projector_lr if is_projector(name) else lr
            groups.setdefault((rate, decay), []).append(self.masters[name])
        self.optimizer = torch.optim.AdamW(
            [dict(params=ps, lr=rate, weight_decay=wd, initial_lr=rate)
             for (rate, wd), ps in groups.items()], betas=betas, eps=eps)
        self.steps = 0
        self.last_mask_stats = {}

    @torch.no_grad()
    def step(self, scale=1.):
        for name, p in self.params.items():
            if p.grad is None:
                raise RuntimeError('SPIDER candidate received no gradient: ' + name)
            self.masters[name].grad = p.grad.detach().float().clone()
        torch.nn.utils.clip_grad_norm_(list(self.masters.values()), self.max_grad_norm,
                                       error_if_nonfinite=True)
        for name, master in self.masters.items():
            self.grad_sums[name].add_(master.grad)
        for group in self.optimizer.param_groups:
            group['lr'] = group['initial_lr'] * scale
        self.optimizer.step()
        stats = {}
        for name, master in self.masters.items():
            mask = selection_mask(self.ranks[name], importance(self.grad_sums[name]))
            master.mul_(mask).add_(self.anchor[name] * (1. - mask))
            self.params[name].copy_(master)
            stats[name] = dict(elements=mask.numel(), selected=int(torch.count_nonzero(mask)),
                               mean_weight=float(mask.mean()))
        self.optimizer.zero_grad(set_to_none=True)
        self.last_mask_stats = stats
        self.steps += 1


def train_spider(model, loader, optimizer, selected, scale_at_step):
    training_mode(model, selected)
    total, examples = 0., 0
    for step, (images, questions, answers) in enumerate(loader):
        model.zero_grad(set_to_none=True)
        loss = model.forward_loss(images, questions, answers, str(next(model.parameters()).device))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite SPIDER loss; round cannot be aggregated')
        loss.backward()
        optimizer.step(scale_at_step(step))
        total += float(loss.detach()) * len(questions)
        examples += len(questions)
    model.zero_grad(set_to_none=True)
    if examples == 0:
        raise ValueError('SPIDER requires a nonempty local training epoch')
    return dict(task_loss=total / examples, steps=optimizer.steps,
                last_learning_rates=[g['lr'] for g in optimizer.optimizer.param_groups],
                last_step_masks=optimizer.last_mask_stats)
