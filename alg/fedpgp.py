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

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import test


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

        text_0, text_sigma, text_full, logits = model(data)

        # Classification loss
        cls_loss = F.cross_entropy(logits, target)

        # Contrastive regularization loss (per-class cosine similarity)
        # text_0, text_sigma, text_full are each (n_cls, 512)
        # Matches official: logits = cat([posi, nega], dim=1); logits /= temp
        posi = cos(text_0, text_sigma)                                      # (n_cls,)
        nega = cos(text_sigma, text_full)                                   # (n_cls,)
        contr_logits = torch.cat(
            (posi.reshape(-1, 1), nega.reshape(-1, 1)), dim=1)             # (n_cls, 2)
        contr_logits = contr_logits / temp
        contr_target = torch.zeros(contr_logits.size(0), dtype=torch.long, device=device)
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
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in client_models]

    with torch.no_grad():
        # --- aggregate sigma ---
        agg = torch.zeros_like(server_sd['sigma'], dtype=torch.float32)
        for w, sd in zip(client_weights, client_sds):
            agg += w * sd['sigma'].float()
        agg = agg.to(server_sd['sigma'].dtype)

        server_sd['sigma'].data.copy_(agg)
        for sd in client_sds:
            sd['sigma'].data.copy_(agg)

        # --- U and V: NOT aggregated, stay per-client ---
        # Zero out server's U and V so server_eval computes ctx = sigma only.
        server_model.U.data.zero_()
        server_model.V.data.zero_()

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

    def client_train(self, c_idx, dataloader, round):
        train_loss, train_acc = _fedpgp_train(
            self.client_model[c_idx], dataloader,
            self.optimizers[c_idx], self.args.device,
            self.mu, self.temp,
        )
        return train_loss, train_acc

    def server_aggre(self):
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
