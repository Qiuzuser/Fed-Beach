"""Federated Surgical Fine-Tuning.

Reference: "Surgical Fine-Tuning Improves Adaptation to Distribution Shifts",
ICLR 2023. arXiv:2210.11466.
Code reference: https://github.com/sagadre/surgical_finetuning

Adaptation notes for BiomedCLIP + Federated Learning:
  - Original paper targets centralised fine-tuning of ResNets/ViTs on corrupted ImageNet.
  - Here we apply the surgical principle to federated training of BiomedCLIP ViT-B/16:
    • Each client fine-tunes the same selected ViT blocks (or auto-tunes per-block LRs).
    • The server aggregates trainable parameters via weighted FedAvg every round.
  - Text encoder and text features are always frozen.
  - Three modes (matching the paper §4):
      'none' : static surgical fine-tuning — blocks selected by tune_option in the model
      'RGN'  : Relative Gradient Norms — per-parameter LR ∝ ‖grad‖/‖param‖
      'eb'   : Entropy-Based criterion  — binary LR (0 or 1) based on EB score ≥ 0.95

Key hyper-parameters (all via getattr with defaults):
    args.lr             -- base learning rate    (default: 1e-3)
    args.weight_decay   -- Adam weight decay     (default: 1e-4)
    args.auto_tune      -- 'none' | 'RGN' | 'eb' (default: 'none')
    args.n_auto_batches -- batches for weight estimation (default: 5)
"""

import copy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


# ---------------------------------------------------------------------------
# Per-layer LR weight computation (faithful to surgical-finetuning/main.py)
# ---------------------------------------------------------------------------

def _compute_auto_weights(model, dataloader, device, auto_tune, n_batches=5):
    """Compute per-parameter LR scaling weights for auto-tune modes.

    Matches get_lr_weights() in the official surgical-finetuning repository:

    RGN (Relative Gradient Norms):
        w_i = ‖∇_i L‖ / ‖θ_i‖
        Then normalise: w_i ← w_i / max(w)
        Higher w → more gradient signal relative to weight magnitude → tune more.

    EB (Entropy-Based criterion):
        score_i = mean( (grad_i²) / (var(grad_i, dim=0) + ε) )
        Binarise: w_i = 1.0 if score_i ≥ 0.95 else 0.0
        (Layer gets full LR only if its gradient is consistently aligned.)

    Computed in train mode over the first `n_batches` mini-batches of the
    local dataloader (matching the per-epoch call in the official code).

    Returns:
        dict {param_name: float}  — LR multiplier for each trainable param.
    """
    model.train()

    named_trainable = [(n, p) for n, p in model.named_parameters()
                       if p.requires_grad]
    if not named_trainable:
        return {}

    param_names = [n for n, _ in named_trainable]
    trainable_params = [p for _, p in named_trainable]

    metrics = defaultdict(list)

    loader_iter = iter(dataloader)
    for _ in range(n_batches):
        try:
            x, y = next(loader_iter)
        except StopIteration:
            break
        x, y = x.to(device), y.to(device)

        # Forward (model is in train mode)
        with clip_autocast(device):
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[-1]
            loss = F.cross_entropy(logits, y.long())

        grads = torch.autograd.grad(
            loss, trainable_params,
            retain_graph=False, allow_unused=True,
        )

        for name, param, grad in zip(param_names, trainable_params, grads):
            if grad is None:
                continue
            if auto_tune == 'RGN':
                # Relative Gradient Norm: ‖grad‖ / ‖param‖
                w = torch.norm(grad).item() / (torch.norm(param.data).item() + 1e-8)
            else:  # 'eb'
                # Entropy-Based: mean( grad² / (var(grad, dim=0) + ε) )
                # dim=0 on 1-D tensor gives scalar var; on 2-D gives row-wise var.
                if grad.dim() == 0:
                    var_g = torch.zeros(1, device=grad.device)
                else:
                    var_g = torch.var(grad, dim=0, keepdim=True)
                tmp = (grad * grad) / (var_g + 1e-8)
                w = tmp.mean().item()
            metrics[name].append(w)

    # Average over batches
    avg = {n: float(np.mean(vs)) if vs else 0.0 for n, vs in metrics.items()}

    if auto_tune == 'RGN':
        max_w = max(avg.values()) if avg else 1.0
        return {n: v / (max_w + 1e-8) for n, v in avg.items()}
    else:  # 'eb'
        return {n: 1.0 if v >= 0.95 else 0.0 for n, v in avg.items()}


def _build_per_param_optimizer(model, lr_weights, base_lr, wd):
    """Adam optimizer with per-parameter learning rates.

    For each trainable param, LR = lr_weights[name] * base_lr.
    Params not present in lr_weights default to LR = base_lr.
    """
    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        w = lr_weights.get(name, 1.0)
        param_groups.append({'params': [param], 'lr': w * base_lr})
    return optim.Adam(param_groups, weight_decay=wd)


# ---------------------------------------------------------------------------
# Training and aggregation helpers
# ---------------------------------------------------------------------------

def _surgicalft_train(model, dataloader, optimizer, loss_fun, device):
    """One epoch of surgical fine-tuning (standard cross-entropy, matches train() in paper)."""
    model.train()
    total_loss = 0.0
    correct = 0
    n_samples = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device).long()
        optimizer.zero_grad()
        with clip_autocast(device):
            out = model(x)
            loss = loss_fun(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (out.argmax(dim=1) == y).sum().item()
        n_samples += len(y)

    n_batches = max(len(dataloader), 1)
    return total_loss / n_batches, correct / max(n_samples, 1)


def _surgicalft_communication(server_model, client_models, client_weights):
    """Weighted FedAvg on all trainable parameters.

    Aggregation scope: all params with requires_grad=True.
    This includes whichever ViT blocks were unfrozen in tune_option.
    The same communication function is used for all auto_tune modes.
    """
    with torch.no_grad():
        server_sd = server_model.state_dict()
        for key, p in server_model.named_parameters():
            if not p.requires_grad:
                continue
            # Weighted average over clients
            avg = torch.zeros_like(p.data)
            for w, cm in zip(client_weights, client_models):
                avg.add_(cm.state_dict()[key], alpha=w)
            server_sd[key].copy_(avg)
            for cm in client_models:
                cm.state_dict()[key].copy_(avg)
    return server_model, client_models


# ---------------------------------------------------------------------------
# Main federated algorithm class
# ---------------------------------------------------------------------------

class surgicalft(torch.nn.Module):
    """Federated Surgical Fine-Tuning for BiomedCLIP.

    Wraps BiomedCLIPSurgicalFTClassifier (model='biomedclip_surgicalft').

    Per-round client flow
    ─────────────────────
    'none'  : SGD/Adam with uniform LR on trainable blocks → FedAvg
    'RGN'   : compute Relative Gradient Norm per param on first n_auto_batches
              mini-batches → rebuild Adam with per-param scaled LR → train → FedAvg
    'eb'    : compute Entropy-Based score per param → binary LR (0 or base_lr) →
              train → FedAvg

    Args (all via getattr with defaults)
    ─────────────────────────────────────
    args.lr             : base learning rate          (default 1e-3)
    args.weight_decay   : AdamW/Adam weight decay     (default 1e-4)
    args.auto_tune      : 'none' | 'RGN' | 'eb'      (default 'none')
    args.n_auto_batches : batches used to estimate LR weights  (default 5)
    """

    def __init__(self, args):
        super(surgicalft, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        self.auto_tune = getattr(args, 'auto_tune', 'none')
        self.n_auto_batches = int(getattr(args, 'n_auto_batches', 5))
        self.base_lr = args.lr
        self.wd = getattr(args, 'weight_decay', 1e-4)
        self.args = args
        self.loss_fun = nn.CrossEntropyLoss()

        n = args.n_clients

        if self.auto_tune == 'none':
            # Static optimizer — same params every round
            self.optimizers = [
                optim.Adam(
                    [p for p in self.client_model[i].parameters() if p.requires_grad],
                    lr=self.base_lr,
                    weight_decay=self.wd,
                )
                for i in range(n)
            ]
        else:
            # Per-round optimizer — rebuilt each client_train call
            self.optimizers = [None] * n

    def client_train(self, c_idx, dataloader, round):
        """Local training for client c_idx.

        auto_tune='none': use static optimizer (trainable blocks fixed by model).
        auto_tune='RGN'/'eb': (re-)compute per-param LR weights at start of round,
            then rebuild Adam with per-param LR groups.
        """
        model = self.client_model[c_idx]

        if self.auto_tune == 'none':
            opt = self.optimizers[c_idx]
        else:
            # Compute auto-tune weights and rebuild optimizer for this round
            lr_weights = _compute_auto_weights(
                model, dataloader, self.args.device,
                self.auto_tune, self.n_auto_batches,
            )
            opt = _build_per_param_optimizer(model, lr_weights, self.base_lr, self.wd)

        train_loss, train_acc = _surgicalft_train(
            model, dataloader, opt, self.loss_fun, self.args.device)

        return train_loss, train_acc

    def server_aggre(self):
        self.server_model, self.client_model = _surgicalft_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        loss, acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return loss, acc

    def server_eval(self, dataloader):
        loss, acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return loss, acc
