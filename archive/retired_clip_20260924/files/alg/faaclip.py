"""FAA-CLIP federated algorithm for BiomedCLIP.

Reference: arXiv:2503.05776, /public/qky/fed/FAA-CLIP

Algorithm overview (Section III-B of the paper)
------------------------------------------------
1. Feature Adaptation Module (FAM / fea_attn):
   Linear(512,512) -> BN1d(512) -> LeakyReLU -> Linear(512,512) -> Softmax(1)
   Applied as: I* = fea_attn(I) ⊙ I  (Hadamard/element-wise product)

2. Contrastive loss L_contr (Eq. 4 in paper):
   Symmetric CLIP InfoNCE over per-sample class-name text features.
   The B×B similarity matrix S has diagonal ground-truth targets:
     L_contr = -1/B Σ_j (1/2)(log p_{j,j} + log q_{j,j})
             = (CE(S, diag) + CE(S^T, diag)) / 2

3. Domain adaptation loss L_DA (Eq. 5-6 in paper):
   Adversarial training via GRL + Discriminator:
     min_{att} max_{D} L = L_contr(att) − λ·L_DA(att, D)
   Converted to standard minimization using a Gradient Reversal Layer (GRL).
   λ = 0.5 (fixed, Section IV-B).
   Total: loss = L_contr + 0.5 * L_DA

4. Global aggregation (Eq. 7): FedAvg over fea_attn parameters ONLY.
   The domain classifier D_i is LOCAL — it is never aggregated.

Optimizer (Section IV-B, exact replication)
--------------------------------------------
    optim.Adam(
        params = [fea_attn.parameters(),
                  domain_classifier.parameters()],
        lr           = 5e-5,        # --lr 5e-5 required on command line
        betas        = (0.9, 0.98),
        eps          = 1e-6,
        weight_decay = 0.02,
    )

Train/eval mode (replicates official totrain/toeval)
-----------------------------------------------------
  Training : model.train()  (backbone + fea_attn in train mode, as in totrain())
             adv.domain_classifier.train()
  Eval     : model.eval()   (backbone + fea_attn in eval mode, as in toeval())

BiomedCLIP adaptation notes
----------------------------
* Feature dim = 512 (BIOMEDCLIP_FEAT_DIM).
  Discriminator(input_dim=512) matches directly.
* Text encoder (bidirectional PubMedBERT) is frozen throughout.
  Per-sample text features are obtained by indexing the precomputed per-class
  text matrix by ground-truth label — identical to calling encode_text per
  sample since the encoder is frozen.
* ISIC / FedGDR leave-one-out: pass --lr 5e-5 explicitly.

Network pairing
---------------
    --alg faaclip  --model biomedclip_faaclip  --lr 5e-5
"""
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Function

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


# --------------------------------------------------------------------------- #
# Adversarial domain alignment (ported from FAA-CLIP/adaptation.py)
# --------------------------------------------------------------------------- #

class _ReverseLayerF(Function):
    """Gradient Reversal Layer (GRL).

    Forward: identity.  Backward: negate gradient × alpha.
    """
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class _Discriminator(nn.Module):
    """Domain discriminator — 8 layers (Section IV-B):

    Linear -> BN -> ReLU -> Linear -> BN -> ReLU -> Linear -> Sigmoid

    input_dim = hidden_dim = 512 for BiomedCLIP.
    """
    def __init__(self, input_dim=512, hidden_dim=512):
        super(_Discriminator, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers(x)


class _AdversarialLoss(nn.Module):
    """GRL-based adversarial domain adaptation loss (Eq. 5 in paper).

    L_DA = -1/(2B) Σ [z_j log D(I*_j) + (1-z_j) log(1 - D(I*_j))]

    Source features (z=1): discriminator minimises → GRL reverses → fea_attn
    learns domain-invariant representations.
    Target features (z=0): discriminator minimises; but since target is detached
    (computed under torch.no_grad in train loop), no gradient reaches fea_attn.

    forward returns:  0.5 * (source_BCE + target_BCE)
    """
    def __init__(self, feat_dim=512, device='cuda'):
        super(_AdversarialLoss, self).__init__()
        self.domain_classifier = _Discriminator(
            input_dim=feat_dim, hidden_dim=feat_dim).to(device)

    def forward(self, source, target, lamb=1.0):
        src_loss = self._adv_result(source, is_source=True, lamb=lamb)
        tgt_loss = self._adv_result(target, is_source=False, lamb=lamb)
        return 0.5 * (src_loss + tgt_loss)

    def _adv_result(self, x, is_source, lamb):
        x = _ReverseLayerF.apply(x, lamb)
        with clip_autocast(x.device):
            pred = self.domain_classifier(x)
        label = torch.ones(len(x), 1) if is_source else torch.zeros(len(x), 1)
        return F.binary_cross_entropy(
            pred.float(), label.float().to(pred.device))


# --------------------------------------------------------------------------- #
# Training helper
# --------------------------------------------------------------------------- #

def _faaclip_train(model, adv, source_loader, target_iter_factory,
                   optimizer, device):
    """One epoch of FAA-CLIP client training.

    Faithfully follows the official training.py (method='ours') and main.py.

    Train/eval modes (matches official totrain):
      model.train()                 — backbone + fea_attn in train mode
      adv.domain_classifier.train() — discriminator in train mode

    Source features  : fea_attn applied WITH gradient.
    Target features  : fea_attn applied under torch.no_grad (official code).
    Both are L2-normalised before the loss functions.

    Loss = L_InfoNCE + 0.5 * L_adversarial
    """
    # Replicate official totrain(): backbone + fea_attn to train mode.
    model.train()
    adv.domain_classifier.train()

    loss_all, total, correct = 0.0, 0, 0
    target_iter = target_iter_factory()

    for src_image, src_label in source_loader:
        if src_image.size(0) < 2:
            # BatchNorm1d layers in fea_attn and discriminator need batch > 1
            continue

        src_image = src_image.to(device).float()
        src_label = src_label.to(device).long()

        # ---- Advance target iterator (cycle on exhaustion) -----------------
        # Mirrors official ``image_t, _, _ = next(target_data)`` inside loop.
        try:
            tgt_batch = next(target_iter)
        except StopIteration:
            target_iter = target_iter_factory()
            try:
                tgt_batch = next(target_iter)
            except StopIteration:
                tgt_batch = None

        # ---- Source: backbone (frozen, encode_image uses no_grad internally)
        #      fea_attn: gradient flows through here.
        with clip_autocast(device):
            src_feat_raw = model.encode_image(src_image)      # (B, 512)
            src_feat_attn = model.attn_features(src_feat_raw)  # fea_attn(f) * f
            src_attn_norm = F.normalize(src_feat_attn, dim=-1)

        # ---- Target: fea_attn applied under torch.no_grad (official code) --
        # Only the discriminator receives gradient from the target branch.
        tgt_attn_norm = None
        if tgt_batch is not None:
            tgt_image = tgt_batch[0] if isinstance(tgt_batch, (list, tuple)) else tgt_batch
            if isinstance(tgt_image, torch.Tensor) and tgt_image.size(0) > 1:
                tgt_image = tgt_image.to(device).float()
                with torch.no_grad(), clip_autocast(device):
                    tgt_feat_raw = model.encode_image(tgt_image)
                    tgt_feat_attn = model.attn_features(tgt_feat_raw)
                    tgt_attn_norm = F.normalize(tgt_feat_attn, dim=-1)

        # ---- CLIP InfoNCE (symmetric, Eq. 4 in paper) ----------------------
        # Per-sample text features: index frozen per-class matrix by label.
        # Equivalent to encode_text(per-sample tokens) since text enc is frozen.
        with clip_autocast(device):
            text_per_sample = model.text_features[src_label]  # (B, 512), normalised
            logit_scale = model.logit_scale.exp()
            logits_i2t = logit_scale * src_attn_norm @ text_per_sample.t()  # (B,B)
            ground_truth = torch.arange(src_image.size(0), device=device)
            cla_loss = (F.cross_entropy(logits_i2t, ground_truth) +
                        F.cross_entropy(logits_i2t.t(), ground_truth)) / 2.0

        # ---- Adversarial domain alignment (Eq. 5-6 in paper, λ=0.5) -------
        adv_loss = torch.tensor(0.0, device=device)
        if tgt_attn_norm is not None and not torch.isnan(src_attn_norm).any():
            adv_loss = adv(src_attn_norm, tgt_attn_norm)

        # ---- Total loss (official: cla_loss + 0.5 * loss_m) ---------------
        loss = cla_loss + 0.5 * adv_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total += src_label.size(0)
        correct += logits_i2t.argmax(dim=1).eq(ground_truth).sum().item()

    n = max(len(source_loader), 1)
    return loss_all / n, (correct / total if total else 0.0)


# --------------------------------------------------------------------------- #
# Evaluation helper
# --------------------------------------------------------------------------- #

def _faaclip_eval(model, dataloader, device):
    """Zero-shot CE evaluation.

    Matches official toeval(): sets backbone AND fea_attn to eval mode so that
    BatchNorm uses running statistics and dropout (if any) is disabled.
    """
    return test(model, dataloader, nn.CrossEntropyLoss(), device)


# --------------------------------------------------------------------------- #
# Aggregation helper
# --------------------------------------------------------------------------- #

def _faaclip_communication(server_model, models, client_weights):
    """FedAvg only on fea_attn parameters (Eq. 7 in paper).

    The per-client domain classifier D_i is LOCAL and never aggregated
    (paper Section III-B; ablation 'w/ shared D' shows no consistent gain).

    BatchNorm's num_batches_tracked is synced from client 0 to avoid integer
    accumulation divergence across the fleet.
    """
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]
    attn_keys = [k for k in server_sd if k.startswith('fea_attn.')]

    with torch.no_grad():
        for key in attn_keys:
            if 'num_batches_tracked' in key:
                # Non-float counter: sync from client 0 (all clients are
                # trained the same number of steps so any client is valid)
                server_sd[key].data.copy_(client_sds[0][key])
                for sd in client_sds:
                    sd[key].data.copy_(server_sd[key])
                continue
            temp = torch.zeros_like(server_sd[key], dtype=torch.float32)
            for w, sd in zip(client_weights, client_sds):
                temp += w * sd[key].float()
            server_sd[key].data.copy_(temp.to(server_sd[key].dtype))
            for sd in client_sds:
                sd[key].data.copy_(server_sd[key])

    return server_model, models


# --------------------------------------------------------------------------- #
# Federated algorithm class
# --------------------------------------------------------------------------- #

class faaclip(torch.nn.Module):
    """FAA-CLIP federated algorithm.

    Recommended usage (ISIC 2019 leave-one-out)
    --------------------------------------------
    python main_leave_one_out.py \\
        --alg  faaclip             \\
        --model biomedclip_faaclip \\
        --lr   5e-5                \\   # official default (Section IV-B)
        --batch 32                 \\
        --iters 300

    Optional:
        --mmd_weight is NOT used (FAA-CLIP uses adversarial loss, not MMD).

    Target domain data
    ------------------
    Domain-adaptation targets are drawn only from another visible client's
    training loader. Held-out client data is reserved exclusively for final
    evaluation and is never exposed to this algorithm during training.
    """

    def __init__(self, args):
        super(faaclip, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        feat_dim = getattr(args, 'faaclip_feat_dim', 512)  # 512 for BiomedCLIP

        # One AdversarialLoss (with local Discriminator) per client.
        # The discriminator is LOCAL — never aggregated to the server.
        self.adv = nn.ModuleList([
            _AdversarialLoss(feat_dim=feat_dim, device=args.device)
            for _ in range(args.n_clients)
        ])

        # Optimizer: fea_attn + domain_classifier (exact replica of official main.py)
        # Official: optim.Adam([fea_attn.params, adv.domain_classifier.params],
        #                       lr=5e-5, betas=(0.9,0.98), eps=1e-6, wd=0.02)
        self.optimizers = [
            optim.Adam(
                params=[
                    {'params': self.client_model[idx].fea_attn.parameters()},
                    {'params': self.adv[idx].domain_classifier.parameters()},
                ],
                lr=args.lr,       # set --lr 5e-5 on command line
                betas=(0.9, 0.98),
                eps=1e-6,
                weight_decay=0.02,
            )
            for idx in range(args.n_clients)
        ]

        self.args = args
        self._train_loaders = [None] * args.n_clients

    def clip_efficiency_extra_parameters(self, client_id):
        module = self.adv[client_id].domain_classifier
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        total = sum(p.numel() for p in module.parameters())
        return trainable, total

    def clip_efficiency_payload(self, client_id):
        shared = [
            value for name, value in self.client_model[client_id].state_dict().items()
            if name.startswith('fea_attn.')
        ]
        return {'upload': shared, 'download': shared}

    def clip_efficiency_memory_payload(self, client_id):
        return self.adv[client_id].domain_classifier

    def clip_checkpoint_state_dict(self):
        """Save local discriminators that are outside the client models."""
        return {
            'version': 1,
            'adv': [module.state_dict() for module in self.adv],
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1:
            raise ValueError('unsupported FAA-CLIP private state version')
        saved_modules = state.get('adv')
        if not isinstance(saved_modules, list) or len(saved_modules) != len(self.adv):
            raise ValueError('FAA-CLIP discriminator count does not match')
        for module, saved in zip(self.adv, saved_modules):
            current = module.state_dict()
            if not isinstance(saved, Mapping) or set(saved) != set(current):
                raise ValueError('FAA-CLIP discriminator keys do not match')
            if any(not isinstance(saved[key], torch.Tensor)
                   or saved[key].shape != current[key].shape
                   for key in current):
                raise ValueError('FAA-CLIP discriminator shapes do not match')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for module, saved in zip(self.adv, state['adv']):
            module.load_state_dict(saved)

    # ------------------------------------------------------------------ #
    # Target-domain iterator factory
    # ------------------------------------------------------------------ #

    def _target_iter_factory(self, c_idx):
        """Return a fresh iterator over visible-client training data only."""
        unseen_client = getattr(self.args, 'unseen_client', -1)
        candidates = [
            client_idx for client_idx, loader in enumerate(self._train_loaders)
            if client_idx not in (c_idx, unseen_client) and loader is not None
        ]
        chosen = candidates[c_idx % len(candidates)] if candidates else c_idx
        target_loader = self._train_loaders[chosen]

        def factory():
            if target_loader is None:
                return iter([])
            return iter(target_loader)

        return factory

    def attach_train_loaders(self, train_loaders):
        """Expose aligned client training loaders; held-out entries must be empty."""
        self._train_loaders = list(train_loaders)

    # ------------------------------------------------------------------ #
    # Required FL interface
    # ------------------------------------------------------------------ #

    def client_train(self, c_idx, dataloader, round):
        self._train_loaders[c_idx] = dataloader
        return _faaclip_train(
            model=self.client_model[c_idx],
            adv=self.adv[c_idx],
            source_loader=dataloader,
            target_iter_factory=self._target_iter_factory(c_idx),
            optimizer=self.optimizers[c_idx],
            device=self.args.device,
        )

    def server_aggre(self):
        self.server_model, self.client_model = _faaclip_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return _faaclip_eval(self.client_model[c_idx], dataloader, self.args.device)

    def server_eval(self, dataloader):
        return _faaclip_eval(self.server_model, dataloader, self.args.device)
