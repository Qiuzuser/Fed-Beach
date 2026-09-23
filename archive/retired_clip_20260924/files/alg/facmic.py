"""Official FACMIC for federated fine-tuning of BiomedCLIP.

Reference: FACMIC (utils/training.py, utils/aggregation.py, adaptation.py) in
/public/qky/fed/FACMIC. Reproduces:
  - CE classification loss via image-text cosine similarity (CLIP zero-shot head)
  - LMMD loss aligning source (training client) and target (unseen client) image
    features by per-class weighting
  - FedAvg only on fea_attn parameters
"""
import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


def _gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = source.size(0) + target.size(0)
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2 = ((total0 - total1) ** 2).sum(2)
    if fix_sigma:
        bw = fix_sigma
    else:
        bw = (L2.detach().sum() / (n_samples ** 2 - n_samples)).clamp_min(1e-6)
    bw = bw / (kernel_mul ** (kernel_num // 2))
    bws = [bw * (kernel_mul ** i) for i in range(kernel_num)]
    return sum(torch.exp(-L2 / b) for b in bws)


def _lmmd_weights(source_label, target_logits, num_class):
    """Compute (weight_ss, weight_tt, weight_st) following adaptation.LMMDLoss."""
    bs = source_label.shape[0]
    s_lab = source_label.detach().cpu().numpy()
    s_oh = np.eye(num_class)[s_lab]
    s_sum = s_oh.sum(axis=0, keepdims=True)
    s_sum[s_sum == 0] = 100.0
    s_oh = s_oh / s_sum

    t_logits = target_logits.detach().float().cpu().numpy()
    t_label = t_logits.argmax(axis=1)
    t_sum = t_logits.sum(axis=0, keepdims=True)
    t_sum[t_sum == 0] = 100.0
    t_norm = t_logits / t_sum

    w_ss = np.zeros((bs, bs), dtype=np.float32)
    w_tt = np.zeros((bs, bs), dtype=np.float32)
    w_st = np.zeros((bs, bs), dtype=np.float32)
    set_s = set(s_lab.tolist())
    set_t = set(t_label.tolist())
    count = 0
    for c in range(num_class):
        if c in set_s and c in set_t:
            sv = s_oh[:, c].reshape(bs, 1)
            tv = t_norm[:, c].reshape(bs, 1)
            w_ss += sv @ sv.T
            w_tt += tv @ tv.T
            w_st += sv @ tv.T
            count += 1
    if count > 0:
        w_ss /= count; w_tt /= count; w_st /= count
    return w_ss, w_tt, w_st


def _lmmd_loss(source_feat, target_feat, source_label, target_logits, num_class):
    bs = source_feat.size(0)
    if target_feat.size(0) < bs:
        return torch.tensor(0.0, device=source_feat.device)
    target_feat = target_feat[:bs]
    target_logits = target_logits[:bs]

    w_ss, w_tt, w_st = _lmmd_weights(source_label, target_logits, num_class)
    w_ss = torch.from_numpy(w_ss).to(source_feat.device)
    w_tt = torch.from_numpy(w_tt).to(source_feat.device)
    w_st = torch.from_numpy(w_st).to(source_feat.device)

    K = _gaussian_kernel(source_feat, target_feat)
    if torch.isnan(K).any():
        return torch.tensor(0.0, device=source_feat.device)
    SS = K[:bs, :bs]; TT = K[bs:, bs:]; ST = K[:bs, bs:]
    return (w_ss * SS + w_tt * TT - 2 * w_st * ST).sum()


def _facmic_train(model, source_loader, target_iter_factory, optimizer, device, num_classes):
    """FACMIC client training: CE(class) + LMMD(source vs target).

    target_iter_factory: callable () -> iterator yielding (image, label) batches
        from the unseen / target domain (cycled).
    """
    model.train()
    loss_all, total, correct = 0.0, 0, 0
    target_iter = target_iter_factory()
    for src_image, src_label in source_loader:
        try:
            tgt_image, _ = next(target_iter)
        except StopIteration:
            target_iter = target_iter_factory()
            tgt_image, _ = next(target_iter)

        if src_image.size(0) < 2 or tgt_image.size(0) < 2:
            continue

        src_image = src_image.to(device).float()
        src_label = src_label.to(device).long()
        tgt_image = tgt_image.to(device).float()

        with clip_autocast(device):
            src_feat_raw = model.encode_image(src_image)
            tgt_feat_raw = model.encode_image(tgt_image)

            src_feat_attn = model.attn_features(src_feat_raw)
            tgt_feat_attn = model.attn_features(tgt_feat_raw)

            # Classification: ATTN source vs class-name text features.
            src_attn_norm = F.normalize(src_feat_attn, dim=-1)
            logits = model.logit_scale.exp() * src_attn_norm @ model.text_features.t()
            cla_loss = F.cross_entropy(logits, src_label)

            # Pseudo-labels for the target use ATTN target features (matches
            # official `i_features = i_features * i_attn; similarity = ...`).
            with torch.no_grad():
                tgt_attn_norm = F.normalize(tgt_feat_attn, dim=-1)
                tgt_sim = (
                    model.logit_scale.exp() * tgt_attn_norm @ model.text_features.t()
                ).softmax(dim=-1)

            # LMMD: ATTN source vs RAW target (the line applying attn to
            # test_features is explicitly commented out in the official code).
            tgt_raw_norm = F.normalize(tgt_feat_raw, dim=-1)
            mmd = _lmmd_loss(src_attn_norm, tgt_raw_norm,
                             src_label, tgt_sim, num_classes)
            loss = cla_loss + mmd

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_all += loss.item()
        total += src_label.size(0)
        correct += logits.argmax(dim=1).eq(src_label).sum().item()
    n = max(len(source_loader), 1)
    return loss_all / n, (correct / total if total else 0.0)


def _facmic_eval(model, dataloader, device):
    return test(model, dataloader, nn.CrossEntropyLoss(), device)


def _facmic_communication(server_model, models, client_weights):
    """FedAvg only on fea_attn parameters (aggmode='att')."""
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in models]
    keys = [k for k in server_sd if k.startswith('fea_attn.')]
    with torch.no_grad():
        for key in keys:
            if 'num_batches_tracked' in key:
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


class facmic(torch.nn.Module):
    def __init__(self, args):
        super(facmic, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)
        self.optimizers = [
            optim.Adam(
                [p for p in self.client_model[idx].parameters() if p.requires_grad],
                lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.02,
            )
            for idx in range(args.n_clients)
        ]
        self.args = args
        self._train_loaders = [None] * args.n_clients

    def _target_iter_factory(self, c_idx):
        """Use another visible client's training data as the LMMD target."""
        unseen_client = getattr(self.args, 'unseen_client', -1)
        candidates = [
            client_idx for client_idx, loader in enumerate(self._train_loaders)
            if client_idx not in (c_idx, unseen_client) and loader is not None
        ]
        chosen = candidates[c_idx % len(candidates)] if candidates else c_idx
        target_loader = self._train_loaders[chosen]

        def factory():
            return iter(target_loader) if target_loader is not None else iter([])
        return factory

    def attach_train_loaders(self, train_loaders):
        """Expose aligned client training loaders; held-out entries must be empty."""
        self._train_loaders = list(train_loaders)

    def clip_efficiency_payload(self, client_id):
        shared = [
            value for name, value in self.client_model[client_id].state_dict().items()
            if name.startswith('fea_attn.')
        ]
        return {'upload': shared, 'download': shared}

    def client_train(self, c_idx, dataloader, round):
        self._train_loaders[c_idx] = dataloader
        target_factory = self._target_iter_factory(c_idx)
        return _facmic_train(
            self.client_model[c_idx], dataloader, target_factory,
            self.optimizers[c_idx], self.args.device,
            self.client_model[c_idx].num_classes)

    def server_aggre(self):
        self.server_model, self.client_model = _facmic_communication(
            self.server_model, self.client_model, self.client_weight)

    def client_eval(self, c_idx, dataloader):
        return _facmic_eval(self.client_model[c_idx], dataloader, self.args.device)

    def server_eval(self, dataloader):
        return _facmic_eval(self.server_model, dataloader, self.args.device)
