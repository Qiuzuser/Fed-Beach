"""FedSelect (CVPR 2024), restricted to original BiomedCLIP visual blocks.

Reference: lapisrocks/fedselect@0949f8a. See docs/CLIP_FedSelect.md for
the two-pass LocalAlt budget, masked server model and code/paper differences.
"""
import copy
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from util.modelsel import modelsel
from util.traineval import clip_autocast, test


def _init_mask_zeros_trainable(model):
    # CPU bool masks avoid retaining extra full int64 model replicas on GPU.
    return OrderedDict((name, torch.zeros_like(p, device='cpu', dtype=torch.bool))
                       for name, p in model.named_parameters() if p.requires_grad)


def _get_mask_from_delta(prune_percent, current_sd, prev_sd, current_mask,
                         bound=.80, invert=True):
    """Released percentile rule: biases stay shared, bound checked BEFORE promotion.

    Ties may promote more than p%, and a promotion may exceed the soft bound.
    Clamp only the undefined tiny-array cutoff; handle empty/zero-rate cases.
    """
    result = copy.deepcopy(current_mask)
    if not 0 <= prune_percent <= 1 or not 0 <= bound <= 1:
        raise ValueError('FedSelect promotion rate and bound must be in [0, 1]')
    if prune_percent == 0:
        return result
    for name, mask in result.items():
        if 'weight' not in name:
            continue
        # Preserve the release's FP32 threshold comparison, including equality
        # rounding at e.g. 0.8; Python double division changes its stop round.
        fraction = (mask.count_nonzero() if invert else (~mask.bool()).count_nonzero()) / mask.numel()
        if fraction.item() > bound:
            continue
        delta = np.abs(current_sd[name].detach().float().cpu().numpy()
                       - prev_sd[name].detach().float().cpu().numpy())
        if not np.isfinite(delta).all():
            raise FloatingPointError(f'non-finite FedSelect parameter delta: {name}')
        mask_np = mask.cpu().numpy().astype(bool)
        candidates = delta[~mask_np if invert else mask_np]
        if candidates.size == 0:
            continue
        index = int(np.round((1 - prune_percent if invert else prune_percent) * candidates.size))
        cutoff = np.sort(candidates)[min(index, candidates.size - 1)]
        updated = (mask_np | (delta >= cutoff)) if invert else (mask_np & (delta > cutoff))
        result[name] = torch.from_numpy(updated).to(device=mask.device, dtype=mask.dtype)
    return result


class _MaskLocalAltSGD(torch.optim.Optimizer):
    """Official masked SGD: private full pass, shared full pass; no momentum."""

    def __init__(self, params, mask, lr=.05):
        params = list(params)
        if mask is None or len(params) != len(mask):
            raise ValueError('FedSelect parameters and ordered masks must align')
        self.mask_list = [v.to(dtype=torch.bool) for v in mask.values()]
        if any(p.shape != m.shape for p, m in zip(params, self.mask_list)):
            raise ValueError('FedSelect parameter/mask shapes differ')
        self._toggle = True
        super().__init__(params, dict(lr=lr))

    def toggle(self):
        self._toggle = not self._toggle

    @torch.no_grad()
    def step(self, closure=None):
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        offset = 0
        for group in self.param_groups:
            for p in group['params']:
                mask = self.mask_list[offset]
                offset += 1  # Missing gradients must not shift later masks.
                if p.grad is None:
                    continue
                active = mask.to(p.device) if self._toggle else (~mask).to(p.device)
                p.add_(p.grad * active, alpha=-group['lr'])
        return loss


def _local_alt(model, criterion, optimizer, dataloader, device,
               clip_grad_norm=False, return_stats=False):
    """One official LocalAlt cycle = two complete data passes (Algorithm 2)."""
    if not optimizer._toggle:
        raise ValueError('LocalAlt must begin with the private phase')
    stats = {}
    total_correct, total_samples = 0, 0
    for phase in ('private', 'shared'):
        loss_sum, batches, samples = 0., 0, 0
        for data, target in dataloader:
            data, target = data.to(device).float(), target.to(device).long()
            optimizer.zero_grad(set_to_none=True)
            with clip_autocast(device):
                logits = model(data)
            loss = criterion(logits.float(), target)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite FedSelect training loss')
            loss.backward()
            if clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.50)
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
            samples += len(target)
            total_correct += (logits.detach().argmax(1) == target).sum().item()
        if not batches:
            raise ValueError('FedSelect needs non-empty local training data')
        stats.update({f'{phase}_loss': loss_sum / batches,
                      f'{phase}_batches': batches, f'{phase}_samples': samples})
        total_samples += samples
        optimizer.toggle()
    optimizer.zero_grad(set_to_none=True)
    loss = (stats['private_loss'] + stats['shared_loss']) / 2
    stats.update(total_loss=loss, data_passes=2, trained_samples=total_samples,
                 train_accuracy=total_correct / total_samples)
    return (loss, stats) if return_stats else loss


@torch.no_grad()
def _fedselect_communication(server_model, client_models, client_masks, client_weights):
    """Average shared coordinates; private values never enter the accumulator.

    Algorithm supplies uniform weights as in the release. Coordinates private
    at every visible client become zero on the server (paper Algorithm 1).
    """
    visible = [i for i, w in enumerate(client_weights) if w > 0]
    if not visible:
        raise ValueError('FedSelect needs visible clients')
    server = dict(server_model.named_parameters())
    clients = [dict(m.named_parameters()) for m in client_models]
    names = list(client_masks[visible[0]])
    if any(list(client_masks[c]) != names for c in visible):
        raise ValueError('FedSelect mask keys/order must match across clients')
    uniform = all(client_weights[c] == client_weights[visible[0]] for c in visible)
    for name in names:
        summed = torch.zeros_like(server[name], dtype=torch.float32)
        count = torch.zeros_like(summed)
        for cid in visible:
            weight = 1. if uniform else client_weights[cid]
            shared = ~client_masks[cid][name].to(device=summed.device, dtype=torch.bool)
            # Avoid 0 * NaN at private entries; never use held-out parameters.
            summed.add_(torch.where(shared, clients[cid][name].to(summed.device), 0),
                        alpha=weight)
            count.add_(shared, alpha=weight)
        average = summed / count.masked_fill(count == 0, 1)
        server[name].copy_(average)
        for cid in visible:
            local = clients[cid][name]
            shared = ~client_masks[cid][name].to(device=local.device, dtype=torch.bool)
            local[shared] = average.to(local.device)[shared]
    return server_model, client_models


class fedselect(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.server_model, self.client_model, self.client_weight = modelsel(args, args.device)
        self.visible = [i for i, w in enumerate(self.client_weight) if w > 0]
        self.client_weight = [1 / len(self.visible) if i in self.visible else 0.
                              for i in range(args.n_clients)]
        self.names = [n for n, p in self.client_model[self.visible[0]].named_parameters() if p.requires_grad]
        if not self.names or any(not n.startswith('visual.trunk.blocks.') for n in self.names):
            raise ValueError('FedSelect may only update original visual Transformer block parameters')
        self.server_model.requires_grad_(False)
        for cid, model in enumerate(self.client_model):
            if cid not in self.visible:
                model.requires_grad_(False)
        self.la_epochs = args.la_epochs
        self.prune_percent, self.prune_target = args.prune_percent / 100, args.prune_target / 100
        self.lth_epoch_iters, self.lr = args.lth_epoch_iters, args.lr
        self.loss_fun = nn.CrossEntropyLoss()
        self.client_masks = [_init_mask_zeros_trainable(m) for m in self.client_model]
        self.client_masks_for_agg = copy.deepcopy(self.client_masks)
        self.client_sd_prev = [self._candidate_snapshot(c) if c in self.visible else OrderedDict()
                               for c in range(args.n_clients)]
        self.optimizers = [self._optimizer(c) if c in self.visible else None for c in range(args.n_clients)]
        self.completed_rounds, self.prepared_round = 0, -1
        self.trained_rounds = [-1] * args.n_clients
        self.sample_counts = [0] * args.n_clients
        self.last_local_stats = {}
        self.last_payload_bytes = [dict(upload=0, download=0) for _ in self.client_model]

    def _optimizer(self, cid):
        params = dict(self.client_model[cid].named_parameters())
        return _MaskLocalAltSGD([params[n] for n in self.names], self.client_masks[cid], lr=self.lr)

    def _candidate_snapshot(self, cid):
        params = dict(self.client_model[cid].named_parameters())
        return OrderedDict((n, params[n].detach().cpu().clone()) for n in self.names)

    @staticmethod
    def _prepare_loader(loader):
        if loader is None:
            return
        dataset = loader.dataset
        while isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
        if hasattr(dataset, 'transform'):
            dataset.transform = transforms.Compose([
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(224), transforms.ToTensor(),
                transforms.Normalize((.48145466, .4578275, .40821073),
                                     (.26862954, .26130258, .27577711)),
            ])

    def attach_train_loaders(self, loaders):
        for cid in self.visible:
            if loaders[cid] is None or len(loaders[cid].dataset) == 0:
                raise ValueError('FedSelect visible clients need non-empty training sets')
            self.sample_counts[cid] = len(loaders[cid].dataset)
            self._prepare_loader(loaders[cid])
        self.args.fedselect_train_sample_counts = list(self.sample_counts)

    def attach_eval_loaders(self, val_loaders, test_loaders):
        for loader in [*val_loaders, *test_loaders, getattr(self.args, 'unseen_data', None)]:
            self._prepare_loader(loader)

    def prepare_round(self, round_idx, train_loaders, tracker=None):
        if round_idx != self.completed_rounds:
            raise ValueError('prepare the next uncompleted FedSelect round')
        if self.prepared_round == round_idx:
            return
        self.last_local_stats = {}
        for cid in self.visible:
            self.client_masks_for_agg[cid] = copy.deepcopy(self.client_masks[cid])
            # Official train_personalized creates a fresh optimizer each round.
            self.optimizers[cid] = self._optimizer(cid)
        self.prepared_round = round_idx

    def client_train(self, c_idx, dataloader, round):
        if c_idx not in self.visible or round != self.prepared_round or round != self.completed_rounds:
            raise ValueError('prepare this FedSelect round before local training')
        if self.trained_rounds[c_idx] == round:
            raise ValueError('one client_train call per FedSelect round; use la_epochs for cycles')
        model = self.client_model[c_idx]
        model.train()
        cycles = []
        for _ in range(self.la_epochs):
            _, stats = _local_alt(model, self.loss_fun, self.optimizers[c_idx], dataloader,
                                  self.args.device, clip_grad_norm=self.args.fedselect_clip_grad,
                                  return_stats=True)
            cycles.append(stats)
        losses = ('private_loss', 'shared_loss', 'total_loss', 'train_accuracy')
        combined = {k: sum(s[k] for s in cycles) / len(cycles) for k in losses}
        for k in ('private_batches', 'shared_batches', 'private_samples', 'shared_samples',
                  'data_passes', 'trained_samples'):
            combined[k] = sum(s[k] for s in cycles)
        combined['learning_rate'] = self.lr
        combined['mask_updated_for_next_round'] = int(round > 0 and round % self.lth_epoch_iters == 0)
        if combined['mask_updated_for_next_round']:
            self.client_masks[c_idx] = _get_mask_from_delta(
                self.prune_percent, dict(model.named_parameters()), self.client_sd_prev[c_idx],
                self.client_masks[c_idx], bound=self.prune_target, invert=True)
            self.client_sd_prev[c_idx] = self._candidate_snapshot(c_idx)
        self.last_local_stats[c_idx] = combined
        self.trained_rounds[c_idx] = round
        return combined['total_loss'], combined['train_accuracy'], combined

    def server_aggre(self):
        if self.prepared_round != self.completed_rounds or any(
                self.trained_rounds[c] != self.completed_rounds for c in self.visible):
            raise RuntimeError('all visible clients must finish before FedSelect aggregation')
        _fedselect_communication(self.server_model, self.client_model,
                                 self.client_masks_for_agg, self.client_weight)
        for cid in self.visible:
            params = dict(self.client_model[cid].named_parameters())
            masks = self.client_masks_for_agg[cid]
            shared_bytes = sum((m.numel() - m.count_nonzero().item()) * params[n].element_size()
                               for n, m in masks.items())
            mask_bytes = sum(m.numel() * m.element_size() for m in masks.values())
            self.last_payload_bytes[cid] = dict(upload=shared_bytes + mask_bytes, download=shared_bytes)
        self.completed_rounds += 1

    def clip_efficiency_payload(self, cid):
        return self.last_payload_bytes[cid]

    @staticmethod
    def _mask_counts(mask):
        total = sum(m.numel() for m in mask.values())
        private = sum(m.count_nonzero().item() for m in mask.values())
        return dict(total=total, private=private, shared=total - private,
                    private_fraction=private / total if total else 0.)

    def clip_round_record(self):
        return dict(round=self.completed_rounds, local=copy.deepcopy(self.last_local_stats),
                    masks_used=[self._mask_counts(m) for m in self.client_masks_for_agg],
                    masks_next_round=[self._mask_counts(m) for m in self.client_masks],
                    payload_bytes=copy.deepcopy(self.last_payload_bytes),
                    global_unshared_fill='zero', aggregation='uniform_per_shared_coordinate')

    def clip_checkpoint_state_dict(self):
        # The common selection-state serializer saves masks and delta references.
        return dict(version=1, completed_rounds=self.completed_rounds,
                    prepared_round=self.prepared_round, trained_rounds=list(self.trained_rounds),
                    sample_counts=list(self.sample_counts), last_local_stats=copy.deepcopy(self.last_local_stats),
                    last_payload_bytes=copy.deepcopy(self.last_payload_bytes))

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1 or state.get('sample_counts') != self.sample_counts:
            raise ValueError('incompatible FedSelect recipe or visible training counts')
        done, prepared = state.get('completed_rounds'), state.get('prepared_round')
        if type(done) is not int or done < 0 or type(prepared) is not int or not -1 <= prepared <= done:
            raise ValueError('invalid FedSelect checkpoint round')
        rounds, payloads = state.get('trained_rounds'), state.get('last_payload_bytes')
        if (not isinstance(rounds, list) or len(rounds) != len(self.client_model)
                or any(type(r) is not int or not -1 <= r <= done for r in rounds)):
            raise ValueError('invalid FedSelect client rounds')
        if not isinstance(payloads, list) or len(payloads) != len(self.client_model):
            raise ValueError('invalid FedSelect communication state')
        for payload in payloads:
            if (not isinstance(payload, dict) or set(payload) != {'upload', 'download'}
                    or any(type(v) is not int or v < 0 for v in payload.values())):
                raise ValueError('invalid FedSelect communication counts')
        if not isinstance(state.get('last_local_stats'), dict):
            raise ValueError('invalid FedSelect training record')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for cid, model in enumerate(self.client_model):
            expected = self.names if cid in self.visible else []
            params = dict(model.named_parameters())
            for group in (self.client_masks[cid], self.client_masks_for_agg[cid], self.client_sd_prev[cid]):
                if list(group) != expected:
                    raise ValueError('invalid FedSelect mask/reference keys')
                for name, value in group.items():
                    if not isinstance(value, torch.Tensor) or value.shape != params[name].shape:
                        raise ValueError('invalid FedSelect mask/reference shapes')
            for name in expected:
                new, old = self.client_masks[cid][name], self.client_masks_for_agg[cid][name]
                if new.dtype != torch.bool or old.dtype != torch.bool or (old & ~new).any():
                    raise ValueError('FedSelect masks must be binary and private sets monotonic')
                if 'weight' not in name and new.any():
                    raise ValueError('FedSelect only personalizes weight tensors')
                if not torch.isfinite(self.client_sd_prev[cid][name]).all():
                    raise ValueError('non-finite FedSelect delta reference')
        for key in ('completed_rounds', 'prepared_round', 'trained_rounds', 'last_local_stats', 'last_payload_bytes'):
            setattr(self, key, copy.deepcopy(state[key]))

    def client_eval(self, c_idx, dataloader):
        return test(self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)

    def server_eval(self, dataloader):
        return test(self.server_model, dataloader, self.loss_fun, self.args.device)
