"""Official LP++ adapted to federated learning for BiomedCLIP.

Reference: methods/linear_probe_p2.py in
/public/qky/fed/FewShot-CLIP-Strong-Baseline

Key faithful elements of LP++ (paper: "A Closer Look at the Few-Shot
Adaptation of Large Vision-Language Models"):
  1. Cache normalized image features for the whole local training set ONCE
     (visual backbone is frozen anyway).
  2. Initialize `fc.weight` with per-class centroids of those cached features.
  3. Auto-compute three hyperparameters from the cached features and the
     frozen text weights:
       * lr_w   = 4 * N / max_eigenvalue(F^T F)
       * lr_alpha = N / (4 * max(sum((F @ W_text)^2, dim=0)))
       * init_alpha_mean = 250 * mean of per-class centroids of (F @ W_text)
  4. SGD(momentum=0.9) with lr=lr_w updates ONLY fc parameters.
  5. alpha_vec (shape [1, K]) is a learnable Parameter but NOT in the optimizer;
     it is updated manually every 10 epochs by `alpha -= lr_alpha * alpha.grad`.
  6. Each "epoch" is one full-batch step on the cached features (no
     mini-batching), matching the official implementation exactly.

Federation: fc.weight, fc.bias, alpha_vec are all FedAvg-aggregated each round.
Clients keep their local cached features and locally-computed lr_alpha (used
only to update alpha_vec); the lr_w-built optimizer is rebuilt per client at
init time.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.linalg import eigh

from util.modelsel import modelsel
from util.traineval import test


def _per_class_sum(features, labels, num_classes):
    """Sum of features per class. Empty classes get a zero vector.

    Matches official utils.compute_centroids, where the divide-by-count line
    is intentionally commented out (i.e. it returns sums, not means).
    """
    out = torch.zeros(num_classes, features.shape[1],
                      dtype=features.dtype, device=features.device)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            out[c] = features[mask].sum(dim=0)
    return out


def _per_class_mean(features, labels, num_classes):
    """Mean of features per class. Used by compute_centroids_alpha."""
    out = torch.zeros(num_classes, features.shape[1],
                      dtype=features.dtype, device=features.device)
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            out[c] = features[mask].mean(dim=0)
    return out


def _lppp_communication(server_model, models, client_weights):
    """FedAvg over fc.weight, fc.bias, alpha_vec (all trainable params)."""
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]
    keys = [k for k, p in server_model.named_parameters() if p.requires_grad]
    with torch.no_grad():
        for key in keys:
            temp = torch.zeros_like(server_sd[key])
            for w, sd in zip(client_weights, client_sds):
                temp += w * sd[key]
            server_sd[key].data.copy_(temp)
            for sd in client_sds:
                sd[key].data.copy_(temp)
    return server_model, models


class lppp(torch.nn.Module):
    def __init__(self, args):
        super(lppp, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.args = args
        self.loss_fun = nn.CrossEntropyLoss()

        n = args.n_clients
        self.optimizers = [None] * n
        self._features = [None] * n
        self._labels = [None] * n
        self._lr_alpha = [None] * n
        self._epoch = [0] * n
        self._inited = [False] * n

    def _init_client(self, c_idx, dataloader):
        device = self.args.device
        model = self.client_model[c_idx]
        model.eval()

        feats, labs = [], []
        with torch.no_grad():
            for images, target in dataloader:
                images = images.to(device).float()
                target = target.to(device).long()
                f = model.get_sel_fea(images)  # already L2-normalized
                feats.append(f.float())
                labs.append(target)
        features = torch.cat(feats, dim=0)
        labels = torch.cat(labs, dim=0)

        K = model.fc.out_features
        D = features.shape[1]
        N = features.shape[0]
        text_weights = model.text_weights.float()  # [D, K]

        with torch.no_grad():
            # fc.weight init: per-class SUM (compute_centroids in official code
            # has its divide-by-count line commented out).
            centroids = _per_class_sum(features, labels, K)
            model.fc.weight.data.copy_(centroids)

            ftT = features @ text_weights  # [N, K]
            temp = (ftT ** 2).sum(dim=0)
            lr_alpha = float(N) / (float(temp.max().item()) * 4.0)

            # init_alpha: compute_centroids_alpha is the per-class MEAN, then
            # `alpha_tilde *= shots` and `alpha_init = 250 / shots * alpha_tilde`
            # simplify to `alpha_init = 250 * mean_per_class`.
            sim_centroids = _per_class_mean(ftT, labels, K)
            init_alpha_mean = (250.0 * sim_centroids).mean().item()
            model.alpha_vec.data.fill_(init_alpha_mean)

        ff_t = (features.t() @ features).detach().cpu().numpy()
        eig_vals, _ = eigh(ff_t)
        max_eigen = float(eig_vals.max())
        lr_w = 4.0 * float(N) / max_eigen

        self.optimizers[c_idx] = optim.SGD(
            model.fc.parameters(), lr=lr_w, momentum=0.9)

        self._features[c_idx] = features
        self._labels[c_idx] = labels
        self._lr_alpha[c_idx] = lr_alpha
        self._epoch[c_idx] = 0
        self._inited[c_idx] = True

    def client_train(self, c_idx, dataloader, round):
        if not self._inited[c_idx]:
            self._init_client(c_idx, dataloader)

        model = self.client_model[c_idx]
        features = self._features[c_idx]
        labels = self._labels[c_idx]
        lr_alpha = self._lr_alpha[c_idx]
        text_weights = model.text_weights.float()
        optimizer = self.optimizers[c_idx]

        model.train()
        vision_logits = model.fc(features)
        text_logits = features @ text_weights
        logits = vision_logits + model.alpha_vec * text_logits
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        if model.alpha_vec.grad is not None:
            model.alpha_vec.grad.zero_()
        loss.backward()
        optimizer.step()

        self._epoch[c_idx] += 1
        if self._epoch[c_idx] % 10 == 0 and model.alpha_vec.grad is not None:
            with torch.no_grad():
                model.alpha_vec.data -= lr_alpha * model.alpha_vec.grad.data

        with torch.no_grad():
            correct = (logits.argmax(dim=1) == labels).float().mean().item()
        return loss.item(), correct

    def server_aggre(self):
        self.server_model, self.client_model = _lppp_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
