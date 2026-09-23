"""Complete FedMedCLIP; official recipe and declared corrections in docs/CLIP_FedMedCLIP.md."""
from collections.abc import Mapping
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms

from alg.fedclip import fedclip_contrastive_loss
from network.fedmedclip_mlp import LocalMLP
from util.modelsel import modelsel
from util.traineval import clip_autocast, test
from util.fedmedclip_codec import pack_fam, unpack_fam


def _crkd_loss(z_s, z_t, T=2.):
    """Mean class-wise KL(target || source), normalized over the batch."""
    if z_s.shape != z_t.shape or z_s.ndim != 2:
        raise ValueError('FAM and private MLP must share the local label space')
    return F.kl_div(F.log_softmax(z_s.float() / T, dim=0),
                    F.softmax(z_t.float() / T, dim=0), reduction='sum') / z_s.shape[1]


def fedmedclip_objective(similarities, mlp_logits, labels, scale):
    """Official equal-direction KL branch; both networks receive gradients."""
    contrastive = fedclip_contrastive_loss(scale * similarities.float(), labels)
    if mlp_logits is None:
        zero = contrastive.new_zeros(())
        return contrastive, contrastive, zero, zero
    classification = F.cross_entropy(mlp_logits.float(), labels)
    mutual = (_crkd_loss(similarities, mlp_logits)
              + _crkd_loss(mlp_logits, similarities)) / 2
    return contrastive + classification + .04 * mutual, contrastive, classification, mutual


def ensemble_probabilities(similarities, mlp_logits):
    """Paper Eq. 10/12: lower Shannon entropy gives the branch more weight."""
    if similarities.shape != mlp_logits.shape:
        raise ValueError('FedMedCLIP ensemble class dimensions differ')
    fam = F.softmax(100. * similarities.float(), dim=-1)
    local = F.softmax(mlp_logits.float(), dim=-1)
    h_fam = -(fam * fam.clamp_min(1e-8).log()).sum(-1, keepdim=True)
    h_local = -(local * local.clamp_min(1e-8).log()).sum(-1, keepdim=True)
    alpha = (h_fam + 1e-8) / (h_fam + h_local + 2e-8)
    return (1 - alpha) * fam + alpha * local


def _fedmedclip_full_train(model, local_mlp, dataloader, optimizer, device):
    model.train()
    if local_mlp is not None:
        local_mlp.train()
    totals = dict(total_loss=0., contrastive_loss=0., mlp_loss=0., class_kl_loss=0.)
    batches, samples, correct, skipped = 0, 0, 0, 0
    for images, labels in dataloader:
        if len(labels) < 2:
            skipped += len(labels)
            continue
        images, labels = images.to(device).float(), labels.to(device).long()
        optimizer.zero_grad(set_to_none=True)
        with clip_autocast(device):
            features = F.normalize(model.attn_features(model.encode_image(images)), dim=-1)
            similarities = features @ model.text_features.t()
            outputs = local_mlp(features) if local_mlp is not None else None
        values = fedmedclip_objective(similarities, outputs, labels, model.logit_scale.exp())
        if not torch.isfinite(values[0]):
            raise FloatingPointError('non-finite FedMedCLIP objective')
        values[0].backward()
        optimizer.step()
        for key, value in zip(totals, values):
            totals[key] += value.item()
        batches += 1
        samples += len(labels)
        with torch.no_grad():
            scores = (ensemble_probabilities(similarities, outputs) if outputs is not None else similarities)
            correct += (scores.argmax(1) == labels).sum().item()
    components = {name: value / max(batches, 1) for name, value in totals.items()}
    components.update(fam_learning_rate=optimizer.param_groups[0]['lr'],
                      mlp_learning_rate=(optimizer.param_groups[1]['lr'] if local_mlp is not None else 0.),
                      trained_samples=samples, skipped_singleton_samples=skipped)
    return components['total_loss'], correct / samples if samples else 0., components


def _test_ensemble(fam_model, local_mlp, dataloader, device):
    fam_model.eval()
    local_mlp.eval()
    losses, predictions, targets = [], [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device).float(), labels.to(device).long()
            with clip_autocast(device):
                features = F.normalize(fam_model.attn_features(fam_model.encode_image(images)), dim=-1)
                similarities = features @ fam_model.text_features.t()
                outputs = local_mlp(features)
            probabilities = ensemble_probabilities(similarities, outputs)
            losses.append(F.nll_loss(probabilities.clamp_min(1e-8).log(), labels).item())
            predictions.append(probabilities.argmax(1).cpu())
            targets.append(labels.cpu())
    if not targets:
        raise ValueError('BACC requires a non-empty evaluation set')
    predictions, targets = torch.cat(predictions), torch.cat(targets)
    recalls = [(predictions[targets == c] == c).float().mean().item() for c in targets.unique()]
    return float(np.mean(losses)), float(np.mean(recalls))


class fedmedclip(nn.Module):
    """Main benchmark method: complete masked FAM + private masked MLP."""
    use_private_mlp = True

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        # modelsel has already installed each client's own class text buffers.
        self.client_mlps = nn.ModuleList([
            LocalMLP(m.text_features.shape[1], m.text_features.shape[1], m.text_features.shape[0])
            .to(args.device) if self.use_private_mlp else None for m in self.client_model
        ])
        self.loss_fun = nn.CrossEntropyLoss()
        self.optimizer_rounds = [-1] * args.n_clients
        self.completed_rounds = 0
        self.last_payload_bytes = [{'upload': 0, 'download': 0} for _ in self.client_model]
        self.optimizers = [self._optimizer(cid, 0) for cid in range(args.n_clients)]

    def _optimizer(self, cid, round_idx):
        multiplier = getattr(self.args, 'fedmedclip_gamma', .97) ** round_idx
        groups = [{'params': self.client_model[cid].fea_attn.parameters(), 'lr': self.args.lr * multiplier}]
        if self.client_mlps[cid] is not None:
            groups.append({'params': self.client_mlps[cid].parameters(),
                           'lr': getattr(self.args, 'lr_mlp', 1e-4) * multiplier})
        return torch.optim.AdamW(groups, betas=(.9, .98), eps=1e-6,
                                 weight_decay=getattr(self.args, 'weight_decay', .02))

    @staticmethod
    def _prepare_loader(loader):
        if loader is None:
            return
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            # The official FedMedCLIP loader explicitly uses ImageNet stats.
            dataset.transform = transforms.Compose([
                transforms.Resize((224, 224)), transforms.ToTensor(),
                transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
            ])

    def attach_train_loaders(self, loaders):
        for cid, loader in enumerate(loaders):
            if self.client_weight[cid] > 0:
                self._prepare_loader(loader)

    def attach_eval_loaders(self, val_loaders, test_loaders):
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def client_train(self, c_idx, dataloader, round):
        if self.client_weight[c_idx] <= 0 or round != self.completed_rounds:
            raise ValueError('FedMedCLIP trains visible clients in the current round only')
        if self.optimizer_rounds[c_idx] != round:
            self.optimizers[c_idx] = self._optimizer(c_idx, round)
            self.optimizer_rounds[c_idx] = round
        return _fedmedclip_full_train(self.client_model[c_idx], self.client_mlps[c_idx],
                                     dataloader, self.optimizers[c_idx], self.args.device)

    @torch.no_grad()
    def server_aggre(self):
        visible = [cid for cid, weight in enumerate(self.client_weight) if weight > 0]
        if (not visible or any(not math.isfinite(w) or w < 0 for w in self.client_weight)
                or any(not math.isclose(self.client_weight[cid], 1. / len(visible)) for cid in visible)):
            raise ValueError('official FedMedCLIP averages visible clients equally')
        if any(self.optimizer_rounds[cid] != self.completed_rounds for cid in visible):
            raise RuntimeError('all visible clients must train before aggregation')
        template = self.server_model.fea_attn.state_dict()
        average = {name: torch.zeros_like(value, device='cpu', dtype=torch.float32)
                   for name, value in template.items()}
        payloads = [{'upload': 0, 'download': 0} for _ in self.client_model]
        for cid in visible:
            packet = pack_fam(self.client_model[cid].fea_attn.state_dict())
            decoded = unpack_fam(packet, template)
            payloads[cid]['upload'] = len(packet)
            for name, value in decoded.items():
                average[name].add_(value, alpha=self.client_weight[cid])
        broadcast = pack_fam(average)
        averaged = unpack_fam(broadcast, template)
        # G/U and P use exactly the same broadcast shared FAM.
        self.server_model.fea_attn.load_state_dict(averaged)
        for cid in visible:
            self.client_model[cid].fea_attn.load_state_dict(averaged)
            payloads[cid]['download'] = len(broadcast)
        self.last_payload_bytes = payloads
        self.completed_rounds += 1

    def client_eval(self, c_idx, dataloader):
        if self.client_mlps[c_idx] is None:
            return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return _test_ensemble(self.client_model[c_idx], self.client_mlps[c_idx], dataloader, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)

    def clip_efficiency_extra_parameters(self, client_id):
        module = self.client_mlps[client_id]
        if module is None:
            return 0, 0
        return (sum(p.numel() for p in module.parameters() if p.requires_grad),
                sum(p.numel() for p in module.parameters()))

    def clip_efficiency_payload(self, client_id):
        """Actual compressed packet bytes incl. metadata, excluding transport."""
        return dict(self.last_payload_bytes[client_id])

    def clip_efficiency_memory_payload(self, client_id):
        return self.client_mlps[client_id]

    def clip_checkpoint_state_dict(self):
        return {'version': 2, 'completed_rounds': self.completed_rounds,
                'optimizer_rounds': list(self.optimizer_rounds), 'client_weight': list(self.client_weight),
                'last_payload_bytes': [dict(item) for item in self.last_payload_bytes],
                'client_mlps': [None if m is None else m.state_dict() for m in self.client_mlps]}

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 2 or state.get('client_weight') != self.client_weight:
            raise ValueError('incompatible FedMedCLIP recipe or aggregation weights')
        completed, rounds = state.get('completed_rounds'), state.get('optimizer_rounds')
        if (type(completed) is not int or completed < 0 or not isinstance(rounds, list)
                or len(rounds) != len(self.client_model)
                or any(type(r) is not int or not -1 <= r <= completed for r in rounds)):
            raise ValueError('invalid FedMedCLIP round state')
        modules = state.get('client_mlps')
        if not isinstance(modules, list) or len(modules) != len(self.client_mlps):
            raise ValueError('missing FedMedCLIP private classifiers')
        for module, saved in zip(self.client_mlps, modules):
            if module is None:
                if saved is not None:
                    raise ValueError('FAM-only ablation cannot load a private classifier')
                continue
            expected = module.state_dict()
            if (not isinstance(saved, Mapping) or set(saved) != set(expected)
                    or any(not isinstance(saved[k], torch.Tensor) or saved[k].shape != v.shape
                           for k, v in expected.items())):
                raise ValueError('FedMedCLIP private classifier label dimensions changed')
        payloads = state.get('last_payload_bytes')
        if (not isinstance(payloads, list) or len(payloads) != len(self.client_model)
                or any(not isinstance(item, Mapping) or set(item) != {'upload', 'download'}
                       or any(type(v) is not int or v < 0 for v in item.values()) for item in payloads)):
            raise ValueError('invalid FedMedCLIP communication byte counts')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for module, saved in zip(self.client_mlps, state['client_mlps']):
            if module is not None:
                module.load_state_dict(saved)
        self.completed_rounds = state['completed_rounds']
        self.optimizer_rounds = list(state['optimizer_rounds'])
        self.last_payload_bytes = [dict(item) for item in state['last_payload_bytes']]


class fedmedclip_full(fedmedclip):
    """Compatibility name for the full algorithm; old checkpoints rejected."""


class fedmedclip_fam_only(fedmedclip):
    """Ablation: masked FAM + contrastive loss, without private MLP or KL."""
    use_private_mlp = False
