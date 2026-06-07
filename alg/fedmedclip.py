"""FedMedCLIP (simplified) and FedMedCLIP-Full: Federated Medical CLIP.

FedMedCLIP      — FAM-only (fea_attn), CE loss, FedAvg on fea_attn.
FedMedCLIP-Full — FAM + private LocalMLP, combined loss, ensemble inference.


Reference: /public/qky/fed/FedMedCLIP  (Ours.py, nets/models.py,
           utils/training.py method='ours', utils/aggregation.py aggmode='att')

Paper highlights vs FACMIC
--------------------------
* fea_attn uses InstanceNorm1d (per-sample, no shared batch stats) + ReLU6
  instead of BatchNorm1d + LeakyReLU.  InstanceNorm1d is batch-size independent
  — beneficial for FL where clients can have very small/heterogeneous batches.
* Training uses only CE classification loss over attended image features vs
  frozen class-name text features.  No LMMD / adversarial term.
  (The LMMD / adv objects in Ours.py are created but not invoked in the 'ours'
  training branch, which is the published method.)
* Global aggregation is FedAvg on fea_attn parameters only (aggmode='att').

Optimizer (from Ours.py defaults)
----------------------------------
    AdamW(fea_attn.parameters(),
          lr=5e-4,  betas=(0.9, 0.98),  eps=1e-6,  weight_decay=0.02)

BiomedCLIP adaptation notes
-----------------------------
* Feature dim = 512 (ViT-B/16 projection head).
* Text encoder (bidirectional PubMedBERT) is always frozen.
* Per-sample text features = model.text_features[label], the pre-computed
  and normalised class-name embeddings stored as a buffer.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import test
from network.fedmedclip_mlp import LocalMLP


# ---------------------------------------------------------------------------
# Local training
# ---------------------------------------------------------------------------

def _fedmedclip_train(model, dataloader, optimizer, device):
    """One local epoch of FedMedCLIP training.

    Loss = CrossEntropy(logit_scale * norm(fea_attn(f) ⊙ f) @ text_feat.T, y)

    This is equivalent to the CLIP contrastive objective in Ours.py (method='ours')
    but adapted to the image-label (not image-text) dataloader format: each
    sample's 'text pair' is its class-name text feature indexed by label.
    """
    model.train()
    loss_all, total, correct = 0.0, 0, 0

    for images, labels in dataloader:
        images = images.to(device).float()
        labels = labels.to(device).long()

        raw_feats  = model.encode_image(images)          # (B, D), frozen backbone
        att_feats  = model.attn_features(raw_feats)      # (B, D), fea_attn gating
        norm_feats = F.normalize(att_feats, dim=-1)      # (B, D)
        logits     = model.logit_scale.exp() * norm_feats @ model.text_features.t()

        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total    += labels.size(0)
        correct  += logits.argmax(dim=1).eq(labels).sum().item()

    n = max(len(dataloader), 1)
    return loss_all / n, correct / total if total else 0.0


# ---------------------------------------------------------------------------
# Server aggregation  (FedAvg on fea_attn only, aggmode='att')
# ---------------------------------------------------------------------------

def _fedmedclip_communication(server_model, client_models, client_weights):
    """Weighted FedAvg restricted to fea_attn parameters.

    Matches communication() in utils/aggregation.py (aggmode='att'):
      - 'num_batches_tracked' keys are not averaged (copy from first client).
      - All other fea_attn keys are weighted-averaged and broadcast back.
    """
    server_sd  = server_model.state_dict()
    client_sds = [m.state_dict() for m in client_models]
    keys = [k for k in server_sd if k.startswith('fea_attn.')]

    with torch.no_grad():
        for key in keys:
            if 'num_batches_tracked' in key:
                server_sd[key].data.copy_(client_sds[0][key])
                for sd in client_sds:
                    sd[key].data.copy_(server_sd[key])
                continue
            agg = torch.zeros_like(server_sd[key], dtype=torch.float32)
            for w, sd in zip(client_weights, client_sds):
                agg += w * sd[key].float()
            server_sd[key].data.copy_(agg.to(server_sd[key].dtype))
            for sd in client_sds:
                sd[key].data.copy_(server_sd[key])

    return server_model, client_models


# ---------------------------------------------------------------------------
# Federated algorithm class
# ---------------------------------------------------------------------------

class fedmedclip(torch.nn.Module):
    """FedMedCLIP federated learning algorithm.

    Trains the attention module (fea_attn) with CE loss; aggregates fea_attn
    parameters via weighted FedAvg.  CLIP backbone is always frozen.

    Hyper-parameters:
        args.lr          -- learning rate (default 5e-4, from Ours.py)
        args.wk_iters    -- local iterations per round (default 1)
    """

    def __init__(self, args):
        super(fedmedclip, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        # Optimiser: AdamW matching Ours.py defaults (beta1=0.9, beta2=0.98,
        # eps=1e-6, weight_decay=0.02).  Only fea_attn parameters are trained.
        self.optimizers = [
            optim.AdamW(
                [p for p in self.client_model[i].parameters() if p.requires_grad],
                lr=args.lr,
                betas=(0.9, 0.98),
                eps=1e-6,
                weight_decay=0.02,
            )
            for i in range(args.n_clients)
        ]

        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        return _fedmedclip_train(
            self.client_model[c_idx],
            dataloader,
            self.optimizers[c_idx],
            self.args.device,
        )

    def server_aggre(self):
        self.server_model, self.client_model = _fedmedclip_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader,
                    self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader,
                    self.loss_fun, self.args.device)


# ===========================================================================
# FedMedCLIP-Full  —  FAM + private LocalMLP + KL regularisation
# ===========================================================================

def _crkd_loss(z_s: torch.Tensor, z_t: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Class-wise KL divergence (crkd_loss from utils/clip_util.py).

    For each class column c, softmax over the batch dimension to get
    discrete distributions, then compute KL(z_s[:, c] || z_t[:, c]).

    Args:
        z_s: (B, C) source logits / similarities
        z_t: (B, C) target logits / similarities
    Returns:
        scalar loss (mean over C classes)
    """
    B, C = z_s.shape
    loss = 0.0
    for c in range(C):
        t_prob      = F.softmax(z_t[:, c] / T, dim=0)
        s_log_prob  = F.log_softmax(z_s[:, c] / T, dim=0)
        loss       += F.kl_div(s_log_prob, t_prob, reduction='sum')
    return loss / C


def _fedmedclip_full_train(model, local_mlp, dataloader, optimizer, device):
    """One local epoch: FAM (fea_attn) + LocalMLP joint training.

    Loss (from Ours.py / training.py 'attn_mlp' branch):
        L_contr   — InfoNCE between normalised gated image features and
                    class-indexed text features (FAM alignment)
        L_MLP     — CrossEntropy of LocalMLP on normalised gated features
        L_sim     — class-wise KL between FAM similarity and MLP logits
        total     = L_contr + L_MLP + 0.04 * L_sim

    BiomedCLIP adaptation notes
    ----------------------------
    * We use model.text_features[labels] as per-sample text proxies because
      the dataloader does not carry raw text.  Each sample's "text partner"
      is its class-name embedding — equivalent to the reference code where
      all per-sample texts are class names.
    * Normalised gated features (norm_feats) are passed to both MLP and the
      similarity computation, matching the reference.
    """
    model.train()
    local_mlp.train()
    loss_all, total, correct = 0.0, 0, 0

    for images, labels in dataloader:
        images = images.to(device).float()
        labels = labels.to(device).long()
        B = images.size(0)

        # ---- Feature extraction ----
        with torch.no_grad():
            raw_feats = model.encode_image(images)          # (B, D), frozen backbone

        att_feats  = model.attn_features(raw_feats)         # (B, D), fea_attn gating
        norm_feats = F.normalize(att_feats, dim=-1)         # (B, D), L2-normalised

        # ---- L_contr: InfoNCE (image ↔ per-sample text proxy) ----
        text_feat_batch = model.text_features[labels]       # (B, D), class prototypes
        # text_features buffer is already L2-normalised
        scale = model.logit_scale.exp()
        logits_per_img = scale * norm_feats @ text_feat_batch.T    # (B, B)
        logits_per_txt = logits_per_img.T
        gt = torch.arange(B, device=device)
        L_contr = (F.cross_entropy(logits_per_img, gt) +
                   F.cross_entropy(logits_per_txt, gt)) / 2.0

        # ---- L_MLP: classification loss of private MLP ----
        outputs = local_mlp(norm_feats)                     # (B, C)
        L_mlp   = F.cross_entropy(outputs, labels)

        # ---- L_sim: class-wise KL between FAM similarity and MLP logits ----
        # Raw dot-product similarity (no temperature scaling), same as reference
        similarities = norm_feats @ model.text_features.T   # (B, C)
        L_sim = (_crkd_loss(similarities, outputs) +
                 _crkd_loss(outputs, similarities)) / 2.0

        loss = L_contr + L_mlp + 0.04 * L_sim

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total    += B
        correct  += logits_per_img.argmax(dim=1).eq(gt).sum().item()

    n = max(len(dataloader), 1)
    return loss_all / n, correct / total if total else 0.0


def _test_ensemble(fam_model, local_mlp, dataloader, device):
    """Entropy-weighted FAM + LocalMLP ensemble inference.

    Matches the 'attn_mlp' evaluation in testing.py (lines 104-188):
        similarity (FAM, softmaxed)  +  softmax(MLP logits)
        per-sample weight alpha = w_mlp / (w_fam + w_mlp)
        where w_i = 1 / (entropy_i + eps)
        ensemble = (1 - alpha) * similarity + alpha * softmax(MLP)
    """
    fam_model.eval()
    local_mlp.eval()
    loss_all    = 0.0
    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device).float()
            labels = labels.to(device).long()

            # FAM path
            raw_feats  = fam_model.encode_image(images)
            att_feats  = fam_model.attn_features(raw_feats)
            norm_feats = F.normalize(att_feats, dim=-1)

            # FAM similarity (softmaxed, matches get_similarity in reference)
            similarity = F.softmax(
                100.0 * norm_feats @ fam_model.text_features.T, dim=-1)  # (B, C)

            # MLP path
            p_mlp = F.softmax(local_mlp(norm_feats), dim=-1)             # (B, C)

            # Per-sample entropy
            eps   = 1e-8
            H_fam = -(similarity * (similarity + eps).log()).sum(-1)     # (B,)
            H_mlp = -(p_mlp     * (p_mlp     + eps).log()).sum(-1)       # (B,)
            w_fam = 1.0 / (H_fam + eps)
            w_mlp = 1.0 / (H_mlp + eps)
            alpha = (w_mlp / (w_fam + w_mlp)).unsqueeze(1)               # (B, 1)

            ensemble = (1.0 - alpha) * similarity + alpha * p_mlp        # (B, C)

            # NLL loss on log-probabilities
            loss = F.nll_loss(ensemble.clamp_min(eps).log(), labels)
            loss_all += loss.item()

            all_preds.append(ensemble.argmax(dim=1).cpu())
            all_targets.append(labels.cpu())

    all_preds   = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    classes     = all_targets.unique()
    recalls     = []
    for c in classes:
        mask = all_targets == c
        if mask.sum() > 0:
            recalls.append((all_preds[mask] == c).float().mean().item())
    bacc = float(np.mean(recalls)) if recalls else 0.0
    return loss_all / max(len(dataloader), 1), bacc


class fedmedclip_full(torch.nn.Module):
    """FedMedCLIP-Full federated learning algorithm.

    Differences from fedmedclip (simplified):
        * Each client has a private LocalMLP (MaskedLinear-based, never aggregated).
        * Training uses a composite loss: L_contr + L_MLP + 0.04 * L_sim.
        * Client evaluation uses entropy-weighted FAM + MLP ensemble.
        * Server evaluation uses FAM-only (no local MLP on server).

    Hyper-parameters:
        args.lr      — learning rate for fea_attn (default 5e-4)
        args.lr_mlp  — learning rate for LocalMLP (default 1e-4)
        args.wk_iters — local iterations per round
    """

    def __init__(self, args):
        super(fedmedclip_full, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        num_classes = args.num_classes
        feat_dim    = 512                    # BiomedCLIP projected feature dim

        # Per-client private MLPs (not aggregated)
        self.client_mlps = [
            LocalMLP(feat_dim=feat_dim, hidden_dim=feat_dim, num_classes=num_classes
                     ).to(args.device)
            for _ in range(args.n_clients)
        ]

        lr_mlp = getattr(args, 'lr_mlp', 1e-4)

        # Joint optimizer: fea_attn + local_mlp per client
        self.optimizers = [
            optim.AdamW(
                [
                    {'params': [p for p in self.client_model[i].parameters()
                                if p.requires_grad],
                     'lr': args.lr, 'betas': (0.9, 0.98)},
                    {'params': self.client_mlps[i].parameters(),
                     'lr': lr_mlp, 'betas': (0.9, 0.98)},
                ],
                eps=1e-6,
                weight_decay=0.02,
            )
            for i in range(args.n_clients)
        ]

        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args

    def client_train(self, c_idx, dataloader, round):
        return _fedmedclip_full_train(
            self.client_model[c_idx],
            self.client_mlps[c_idx],
            dataloader,
            self.optimizers[c_idx],
            self.args.device,
        )

    def server_aggre(self):
        # FedAvg only on fea_attn — same as simplified FedMedCLIP
        self.server_model, self.client_model = _fedmedclip_communication(
            self.server_model, self.client_model, self.client_weight)
        # LocalMLP parameters are NOT touched; each client keeps its own.

    def client_eval(self, c_idx, dataloader):
        return _test_ensemble(
            self.client_model[c_idx],
            self.client_mlps[c_idx],
            dataloader,
            self.args.device,
        )

    def server_eval(self, dataloader):
        # Server has no local MLP — evaluate FAM-only
        return test(self.server_model, dataloader,
                    self.loss_fun, self.args.device)
