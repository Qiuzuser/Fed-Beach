"""FedPGP: Harmonizing Generalization and Personalization in Federated Prompt Learning.

Reference: Cui et al., ICML 2024. arXiv:2405.09771.

Adaptation notes for BiomedCLIP:
  - Original FedPGP uses CLIP (GPT-style text encoder, EOS pooling).
  - BiomedCLIP uses bidirectional PubMedBERT (CLS pooling via learned pooler + projection).
  - The prompt learner in BiomedCLIPFedPGPClassifier injects learnable ctx tokens at
    positions 1..n_ctx (between [CLS] and class name), matching the CoOp convention
    already established for BiomedCLIP in this codebase (BiomedCLIPPromptClassifier).
  - All other algorithmic details (low-rank decomposition, contrastive loss, sigma-only
    FedAvg) are identical to the paper.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.clip.model_selection import modelsel
from util.clip.training import clip_autocast, test


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _fedpgp_train(model, dataloader, optimizer, device, mu, temp):
    """One local epoch of FedPGP training.

    Loss:
        L_cls   = CE(logits, y)                             -- classification
        posi    = cos(text_0,  text_sigma)                  -- anchor vs global
        nega    = cos(text_sigma, text_full)                -- global vs full ctx
        L_contr = CE([[posi, nega] / temp], target=0)       -- regularization
        L_total = L_cls + mu * L_contr

    Args:
        model:      BiomedCLIPFedPGPClassifier (must be in train mode).
        dataloader: source domain DataLoader.
        optimizer:  SGD/Adam over model.sigma, model.U, model.V.
        device:     torch device.
        mu:         contrastive loss weight.
        temp:       contrastive logit temperature.

    Returns:
        (avg_loss, balanced_accuracy)
    """
    model.train()
    cos = nn.CosineSimilarity(dim=-1)
    loss_all = 0.0
    total = 0
    correct = 0

    for data, target in dataloader:
        data = data.to(device).float()
        target = target.to(device).long()

        with clip_autocast(device):
            text_0, text_sigma, text_full, logits = model(data)

            # Classification loss
            cls_loss = F.cross_entropy(logits, target)

            # Contrastive regularization loss (per-class cosine similarity)
            # text_0, text_sigma, text_full are each (n_cls, 512)
            # Matches official: logits = cat([posi, nega], dim=1); logits /= temp
            posi = cos(text_0, text_sigma)                                  # (n_cls,)
            nega = cos(text_sigma, text_full)                               # (n_cls,)
            contr_logits = torch.cat(
                (posi.reshape(-1, 1), nega.reshape(-1, 1)), dim=1)         # (n_cls, 2)
            contr_logits = contr_logits / temp
            contr_target = torch.zeros(
                contr_logits.size(0), dtype=torch.long, device=device)
            contr_loss = F.cross_entropy(contr_logits, contr_target)

            loss = cls_loss + mu * contr_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total += target.size(0)
        correct += logits.detach().argmax(dim=1).eq(target).sum().item()

    n_batches = max(len(dataloader), 1)
    acc = correct / total if total > 0 else 0.0
    return loss_all / n_batches, acc


# ---------------------------------------------------------------------------
# FedAvg aggregation -- sigma only
# ---------------------------------------------------------------------------

def _fedpgp_communication(server_model, client_models, client_weights):
    """Aggregate sigma via FedAvg; U and V remain local (not aggregated).

    The server model represents the *global* prompt branch (sigma only).
    After aggregation we zero out U and V on the server so that at eval time
    the server uses ctx = 0 @ 0 + sigma = sigma, which is the intended
    "global prompt without any local personalisation".

    Without this zero-out the server model would compute ctx = U_init @ V_init
    + sigma, where U_init, V_init are random (std=0.02) initial values that
    were never trained, corrupting the global prompt and degrading A_G / A_U.

    Args:
        server_model:   reference model (sigma gets updated to global average).
        client_models:  list of per-client models.
        client_weights: list of per-client aggregation weights (sum to 1).

    Returns:
        (server_model, client_models) with sigma synchronized.
    """
    if len(client_models) != len(client_weights):
        raise ValueError('models and client_weights must have equal lengths')
    if (any(not math.isfinite(w) or w < 0 for w in client_weights)
            or not math.isclose(sum(client_weights), 1.0)):
        raise ValueError('client_weights must be non-negative and sum to one')
    visible = [(w, model) for w, model in zip(client_weights, client_models) if w > 0]

    with torch.no_grad():
        # Only shared sigma is communicated. Exclude held-out clients entirely,
        # including from tensor arithmetic (zero times NaN is still NaN).
        agg = torch.zeros_like(server_model.sigma, dtype=torch.float32)
        for w, model in visible:
            agg.add_(model.sigma.float(), alpha=w)
        agg = agg.to(server_model.sigma.dtype)

        server_model.sigma.copy_(agg)
        for _, model in visible:
            model.sigma.copy_(agg)

        # --- U and V: NOT aggregated, stay per-client ---
        # Zero out server's U and V so server_eval computes ctx = sigma only.
        server_model.U.zero_()
        server_model.V.zero_()

    return server_model, client_models


# ---------------------------------------------------------------------------
# Main federated algorithm class
# ---------------------------------------------------------------------------

class fedpgp(torch.nn.Module):
    """FedPGP federated learning algorithm for BiomedCLIP.

    Each client maintains private U, V (local low-rank factors) and
    shared sigma (global text prompt component, aggregated each round).

    Hyper-parameters (from args, with defaults):
        args.fedpgp_mu   (float, default 1.0) -- contrastive loss weight mu
        args.fedpgp_temp (float, default 0.5) -- contrastive temperature
        args.lr                               -- learning rate
    """

    def __init__(self, args):
        super(fedpgp, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        # Zero out server model's U and V so that server_eval always computes
        # ctx = sigma (global prompt only), without local personalisation noise.
        with torch.no_grad():
            self.server_model.U.data.zero_()
            self.server_model.V.data.zero_()

        # Optimise all three trainable parameters (sigma, U, V) together.
        # Exact match to official FedPGP (Dassl build_optimizer defaults):
        #   NAME=sgd, LR=0.001, MOMENTUM=0.9, WEIGHT_DECAY=5e-4,
        #   SGD_DAMPNING=0, SGD_NESTEROV=False
        self.optimizers = [
            optim.SGD(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, momentum=0.9, weight_decay=5e-4,
                dampening=0, nesterov=False,
            )
            for idx in range(args.n_clients)
        ]

        self.loss_fun = nn.CrossEntropyLoss()
        self.mu = getattr(args, 'fedpgp_mu', 1.0)
        self.temp = getattr(args, 'fedpgp_temp', 0.5)
        self.args = args
        self._loaders_attached = False
        self.train_sample_counts = []

    def attach_train_loaders(self, loaders):
        """Weight sigma by visible training sample counts, as in official FedPGP."""
        if self._loaders_attached:
            raise RuntimeError('training loaders have already been attached')
        if len(loaders) != self.args.n_clients:
            raise ValueError('training loader count does not match clients')
        unseen = getattr(self.args, 'unseen_client', -1)
        counts = [len(loader.dataset) if cid != unseen and loader is not None else 0
                  for cid, loader in enumerate(loaders)]
        if not sum(counts) or any(n <= 0 for cid, n in enumerate(counts) if cid != unseen):
            raise ValueError('every visible client needs a non-empty training set')
        self.train_sample_counts = counts
        self.client_weight = [n / sum(counts) for n in counts]
        self._loaders_attached = True

    def clip_checkpoint_state_dict(self):
        return {'version': 1, 'client_weight': list(self.client_weight),
                'train_sample_counts': list(self.train_sample_counts)}

    def validate_clip_checkpoint_state_dict(self, state):
        if not self._loaders_attached or state != self.clip_checkpoint_state_dict():
            raise ValueError('FedPGP training sample counts or aggregation configuration changed')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)

    def client_train(self, c_idx, dataloader, round):
        if not self._loaders_attached or self.client_weight[c_idx] <= 0:
            raise RuntimeError('attach visible training loaders before local training')
        train_loss, train_acc = _fedpgp_train(
            self.client_model[c_idx], dataloader,
            self.optimizers[c_idx], self.args.device,
            self.mu, self.temp,
        )
        return train_loss, train_acc

    def server_aggre(self):
        if not self._loaders_attached:
            raise RuntimeError('attach training loaders before sample-weighted aggregation')
        self.server_model, self.client_model = _fedpgp_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        loss, acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return loss, acc

    def server_eval(self, dataloader):
        loss, acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return loss, acc
