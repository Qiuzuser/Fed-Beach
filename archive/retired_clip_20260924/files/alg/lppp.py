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
from collections.abc import Mapping
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.linalg import eigh

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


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
        self._cache_rng_state = [None] * n

    @staticmethod
    def _capture_cache_rng_state():
        state = {
            'torch': torch.get_rng_state().clone(),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
        }
        if torch.cuda.is_available():
            state['cuda'] = [value.clone() for value in torch.cuda.get_rng_state_all()]
        return state

    @staticmethod
    def _restore_cache_rng_state(state):
        torch.set_rng_state(state['torch'])
        np.random.set_state(state['numpy'])
        random.setstate(state['python'])
        if 'cuda' in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda'])

    def clip_checkpoint_state_dict(self):
        """Save small reconstruction metadata, never cached feature tensors."""
        clients = []
        for client_idx, initialized in enumerate(self._inited):
            optimizer = self.optimizers[client_idx]
            clients.append({
                'initialized': initialized,
                'epoch': self._epoch[client_idx],
                'lr_alpha': self._lr_alpha[client_idx],
                'lr_w': (optimizer.param_groups[0]['lr']
                         if optimizer is not None else None),
                'cache_rng_state': self._cache_rng_state[client_idx],
            })
        return {'version': 2, 'clients': clients}

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 2:
            raise ValueError('unsupported LP++ private state version')
        clients = state.get('clients')
        if not isinstance(clients, list) or len(clients) != len(self.client_model):
            raise ValueError('LP++ private client count does not match')
        for saved in clients:
            if not isinstance(saved, Mapping):
                raise TypeError('LP++ private client state must be a mapping')
            initialized = saved.get('initialized')
            epoch = saved.get('epoch')
            if not isinstance(initialized, bool):
                raise TypeError('LP++ initialized flag must be boolean')
            if not isinstance(epoch, int) or epoch < 0:
                raise ValueError('LP++ epoch must be a non-negative integer')
            fields = ('lr_alpha', 'lr_w', 'cache_rng_state')
            if not initialized:
                if epoch != 0 or any(saved.get(name) is not None for name in fields):
                    raise ValueError('uninitialized LP++ client has dynamic state')
                continue

            lr_alpha = saved.get('lr_alpha')
            lr_w = saved.get('lr_w')
            rng_state = saved.get('cache_rng_state')
            if (not isinstance(lr_alpha, (int, float))
                    or not np.isfinite(lr_alpha) or lr_alpha <= 0):
                raise ValueError('LP++ lr_alpha must be finite and positive')
            if (not isinstance(lr_w, (int, float))
                    or not np.isfinite(lr_w) or lr_w <= 0):
                raise ValueError('LP++ lr_w must be finite and positive')
            if (not isinstance(rng_state, Mapping)
                    or not {'torch', 'numpy', 'python'} <= set(rng_state)):
                raise ValueError('LP++ cache RNG state is incomplete')
            torch_state = rng_state['torch']
            if not isinstance(torch_state, torch.Tensor):
                raise TypeError('LP++ cache torch RNG state must be a tensor')
            numpy_probe = np.random.RandomState()
            numpy_probe.set_state(rng_state['numpy'])
            python_probe = random.Random()
            python_probe.setstate(rng_state['python'])

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for client_idx, saved in enumerate(state['clients']):
            initialized = saved['initialized']
            self._inited[client_idx] = initialized
            self._epoch[client_idx] = saved['epoch']
            self._lr_alpha[client_idx] = saved['lr_alpha']
            self._features[client_idx] = None
            self._labels[client_idx] = None
            self._cache_rng_state[client_idx] = saved['cache_rng_state']
            if not initialized:
                self.optimizers[client_idx] = None
                continue
            self.optimizers[client_idx] = optim.SGD(
                self.client_model[client_idx].fc.parameters(),
                lr=saved['lr_w'], momentum=0.9)

    def _extract_cache(self, c_idx, dataloader):
        device = self.args.device
        model = self.client_model[c_idx]
        was_training = model.training
        model.eval()
        feats, labs = [], []
        try:
            with torch.no_grad():
                for images, target in dataloader:
                    images = images.to(device).float()
                    target = target.to(device).long()
                    with clip_autocast(device):
                        feature = model.get_sel_fea(images)
                    feats.append(feature.float())
                    labs.append(target)
        finally:
            model.train(was_training)
        if not feats:
            raise ValueError(f'LP++ client {c_idx} has no training samples')
        return torch.cat(feats, dim=0), torch.cat(labs, dim=0)

    @staticmethod
    def _cache_learning_rates(features, text_weights):
        sample_count = features.shape[0]
        similarities = features @ text_weights
        alpha_denom = float((similarities ** 2).sum(dim=0).max().item()) * 4.0
        if alpha_denom <= 0:
            raise ValueError('LP++ alpha learning-rate denominator is zero')
        lr_alpha = float(sample_count) / alpha_denom
        ff_t = (features.t() @ features).detach().cpu().numpy()
        max_eigen = float(eigh(ff_t, eigvals_only=True).max())
        if max_eigen <= 0:
            raise ValueError('LP++ classifier learning-rate denominator is zero')
        return lr_alpha, 4.0 * float(sample_count) / max_eigen

    def _rebuild_cache(self, c_idx, dataloader):
        """Recreate disposable features without reinitializing learned weights."""
        resume_rng = self._capture_cache_rng_state()
        try:
            self._restore_cache_rng_state(self._cache_rng_state[c_idx])
            features, labels = self._extract_cache(c_idx, dataloader)
        finally:
            self._restore_cache_rng_state(resume_rng)

        model = self.client_model[c_idx]
        rebuilt_lr_alpha, rebuilt_lr_w = self._cache_learning_rates(
            features, model.text_weights.float())
        saved_lr_w = self.optimizers[c_idx].param_groups[0]['lr']
        if (not np.isclose(rebuilt_lr_alpha, self._lr_alpha[c_idx], rtol=1e-5)
                or not np.isclose(rebuilt_lr_w, saved_lr_w, rtol=1e-5)):
            raise RuntimeError('LP++ feature cache reconstruction is not deterministic')
        self._features[c_idx] = features
        self._labels[c_idx] = labels

    def _init_client(self, c_idx, dataloader):
        model = self.client_model[c_idx]
        self._cache_rng_state[c_idx] = self._capture_cache_rng_state()
        features, labels = self._extract_cache(c_idx, dataloader)

        num_classes = model.fc.out_features
        text_weights = model.text_weights.float()
        similarities = features @ text_weights
        lr_alpha, lr_w = self._cache_learning_rates(features, text_weights)

        with torch.no_grad():
            # The official implementation initializes these learned parameters
            # once. Resume cache reconstruction must never repeat these writes.
            centroids = _per_class_sum(features, labels, num_classes)
            model.fc.weight.data.copy_(centroids)
            sim_centroids = _per_class_mean(
                similarities, labels, num_classes)
            model.alpha_vec.data.fill_((250.0 * sim_centroids).mean().item())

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
        elif self._features[c_idx] is None:
            self._rebuild_cache(c_idx, dataloader)

        model = self.client_model[c_idx]
        features = self._features[c_idx]
        labels = self._labels[c_idx]
        lr_alpha = self._lr_alpha[c_idx]
        text_weights = model.text_weights.float()
        optimizer = self.optimizers[c_idx]

        model.train()
        with clip_autocast(self.args.device):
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
