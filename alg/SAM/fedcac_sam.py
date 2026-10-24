"""FedCAC + Late FT-SAM: full global model and post-broadcast client models.

Reference: Fling faebd065, CIFAR-10 FedCAC configuration: SGD .1, momentum
.9, weight decay 0, fresh optimizer per client/round, tau=.5, beta=100.
Classification CE becomes unweighted, independent-pixel BCE for OD/OC.
All sensitivity, mask overlap and communication are restricted to the common
Late FT trainable set. Frozen SAM weights never enter the critical masks.
"""
import copy
import math

import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import _cpu_snapshot
from network.SAM.sam_selective import configure_late_ft


def critical_masks(before, after, tau):
    """Original tensor-wise FedCAC threshold, including ties and tiny scores.

    Only selected, trainable parameters are passed here. An all-zero *trainable*
    tensor retains the release's all-critical behavior when int(tau*N)>0.
    """
    if not math.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError('fedcac_tau must be finite and in [0, 1]')
    if before.keys() != after.keys():
        raise ValueError('FedCAC before/after parameter keys differ')
    masks = {}
    for name, value in after.items():
        if not torch.isfinite(value).all():
            raise ValueError(f'Non-finite FedCAC parameter: {name}')
        score = ((value - before[name]) * value).abs()
        if not torch.isfinite(score).all():
            raise ValueError(f'Non-finite FedCAC importance score: {name}')
        flat = score.reshape(-1)
        count = int(tau * flat.numel())
        if count == 0:
            masks[name] = torch.zeros_like(value, dtype=torch.bool)
            continue
        threshold = torch.topk(flat, count).values[-1]
        if threshold <= 1e-10:
            nonzero = flat[flat > 1e-20]
            if nonzero.numel():
                threshold = nonzero.min()
        masks[name] = score >= threshold
    return masks


def collaboration_groups(masks, round_num, beta):
    """Fling's directed overlap and time-dependent threshold, in FP32 on CPU.

    Empty masks have overlap 0 (the release divides by zero). Their critical
    branch is unused, so their post-broadcast parameters are fully global.
    """
    if isinstance(beta, bool) or not isinstance(beta, int) or beta < 1:
        raise ValueError('fedcac_beta must be a positive integer')
    ids = list(masks)
    if not ids or round_num < 1:
        raise ValueError('FedCAC needs visible clients and a positive round number')
    counts = {c: sum(int(v.sum()) for v in masks[c].values()) for c in ids}
    overlap = torch.zeros((len(ids), len(ids)), dtype=torch.float32)
    for i, c in enumerate(ids):
        for j, other in enumerate(ids):
            if i == j:
                overlap[i, j] = 1
            elif counts[c]:
                distance = sum(int(torch.count_nonzero(masks[c][n] ^ masks[other][n])) for n in masks[c])
                overlap[i, j] = 1 - torch.tensor(distance, dtype=torch.int64) / float(2 * counts[c])
    if len(ids) > 1:
        off_diagonal = overlap[~torch.eye(len(ids), dtype=torch.bool)]
        average = off_diagonal.sum() / (len(ids) * (len(ids) - 1))
        threshold = average + round_num / beta * (off_diagonal.max() - average)
    else:
        threshold = torch.tensor(0., dtype=torch.float32)
    groups = {
        c: [c] + [other for j, other in enumerate(ids) if other != c and overlap[i, j] >= threshold]
        for i, c in enumerate(ids)
    }
    details = {'round': round_num, 'beta': beta, 'threshold': float(threshold),
               'critical_counts': counts, 'collaborators': groups,
               'overlap': {c: {other: float(overlap[i, j]) for j, other in enumerate(ids) if other != c}
                           for i, c in enumerate(ids)}}
    return groups, details


class FedCACLateFTSAM(FedAvgSAM):
    default_hparams = {'lr': 0.1, 'weight_decay': 0.0, 'lateft_last_k': 6,
                       'fedcac_momentum': 0.9, 'fedcac_tau': 0.5, 'fedcac_beta': 100}
    fingerprint_keys = ('lateft_last_k', 'fedcac_momentum', 'fedcac_tau', 'fedcac_beta')
    has_private_params = True
    scope_version = 'fedcac_sam_late_original_blocks_decoder_v1'

    def __init__(self, args, train_sizes):
        if not math.isfinite(args.fedcac_tau) or not 0 <= args.fedcac_tau <= 1:
            raise ValueError('fedcac_tau must be finite and in [0, 1]')
        if not math.isfinite(args.fedcac_momentum) or not 0 <= args.fedcac_momentum < 1:
            raise ValueError('fedcac_momentum must be finite and in [0, 1)')
        if args.fedcac_beta < 1:
            raise ValueError('fedcac_beta must be positive')
        super().__init__(args, train_sizes)
        self.personal_states = {c: _cpu_snapshot(self.global_state) for c in self.client_weights}
        self.critical_masks = {}
        self.completed_rounds = 0
        self.last_components = {}
        self.last_collaboration = {}
        self._pending_states = {}
        self._pending_masks = {}

    def build_model(self, args):
        return configure_late_ft(super().build_model(args), args.lateft_last_k)

    def make_optimizer(self):
        # Base client_train creates a fresh optimizer each round, matching Fling.
        return torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                               lr=self.args.lr, momentum=self.args.fedcac_momentum,
                               weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        if getattr(self.args, 'recipe', 'legacy') == 'unified':
            return self.segmentation_loss(outputs, labels)
        return F.binary_cross_entropy_with_logits(outputs, labels)

    def load_client(self, client_id):
        self._load(self.personal_states[client_id])

    def client_train(self, client_id, loader, round_idx):
        if round_idx != self.completed_rounds:
            raise ValueError('FedCAC local training round does not match the saved collaboration state')
        if client_id in self._pending_states:
            raise ValueError('FedCAC received duplicate training for a client in one round')
        loss = super().client_train(client_id, loader, round_idx)
        self.last_components[client_id] = {'bce': loss, 'steps': len(loader), 'lr': self.args.lr}
        return loss

    def collect_update(self, client_id, update):
        if client_id not in self.client_weights or client_id in self._pending_states:
            raise ValueError('FedCAC update must come once from each visible client')
        if update.keys() != self.global_state.keys():
            raise ValueError('FedCAC update includes missing or out-of-scope parameters')
        masks = critical_masks(self.personal_states[client_id], update, self.args.fedcac_tau)
        self._pending_states[client_id] = update
        self._pending_masks[client_id] = masks
        # All trained coordinates, including critical ones, contribute to G/U.
        self._add_weighted(update, self.client_weights[client_id])

    def server_aggre(self):
        if set(self._pending_states) != set(self.client_weights):
            raise RuntimeError('FedCAC aggregation requires updates from all visible clients')
        ordered_masks = {c: self._pending_masks[c] for c in self.client_weights}
        groups, details = collaboration_groups(ordered_masks, self.completed_rounds + 1, self.args.fedcac_beta)
        global_state = self._aggregate
        personalized = {}
        for c, collaborators in groups.items():
            personalized[c] = {}
            for name in global_state:
                # Equal-weight collaborator average, starting with self as in Fling.
                customized = self._pending_states[c][name].clone()
                for other in collaborators[1:]:
                    customized.add_(self._pending_states[other][name])
                customized.div_(len(collaborators))
                personalized[c][name] = torch.where(ordered_masks[c][name], customized, global_state[name])
        self.global_state = global_state
        self.personal_states = personalized
        self.critical_masks = ordered_masks
        self.completed_rounds += 1
        self.last_collaboration = details
        total = sum(v.numel() for v in self.global_state.values())
        for c in self.client_weights:
            self.last_components.setdefault(c, {}).update(
                critical_count=details['critical_counts'][c],
                critical_fraction=details['critical_counts'][c] / total,
                collaborators=groups[c], overlap=details['overlap'][c],
                collaboration_threshold=details['threshold'])
        self._pending_states, self._pending_masks, self._aggregate = {}, {}, None
        self._load(self.global_state)

    def personal_model(self, client_id):
        # Already composed at broadcast; evaluation must not average or retrain it.
        if self._pending_states:
            raise RuntimeError('FedCAC personal evaluation requires aggregation and broadcast first')
        self.load_client(client_id)
        return self.model

    def communication_payloads(self):
        value_bytes = sum(v.numel() * v.element_size() for v in self.global_state.values())
        mask_bytes = sum(v.numel() for v in self.global_state.values())  # bool, one byte, not bit-packed
        # Upload parameters+mask; download full global+customized parameters (Algorithm 1).
        return {c: (value_bytes + mask_bytes, 2 * value_bytes) for c in self.client_weights}

    def _contract(self):
        return {'version': self.scope_version, 'last_k': self.args.lateft_last_k,
                'tau': self.args.fedcac_tau, 'beta': self.args.fedcac_beta,
                'visible_clients': list(self.client_weights), 'trainable_names': list(self.global_state)}

    def state_dict(self):
        if self._pending_states:
            raise RuntimeError('FedCAC checkpoints require a completed aggregation/broadcast round')
        return {'global_state': self.global_state, 'personal_states': self.personal_states,
                'critical_masks': self.critical_masks, 'completed_rounds': self.completed_rounds,
                'last_collaboration': self.last_collaboration, 'fedcac_contract': self._contract()}

    def load_state_dict(self, state):
        if state.get('fedcac_contract') != self._contract():
            raise ValueError('FedCAC checkpoint has different scope, clients or collaboration settings')
        ids = set(self.client_weights)
        if set(state['personal_states']) != ids:
            raise ValueError('FedCAC checkpoint is missing visible personal states')
        for values in [state['global_state'], *state['personal_states'].values()]:
            if values.keys() != self.global_state.keys():
                raise ValueError('FedCAC checkpoint has incompatible parameter names')
            for name, value in values.items():
                if value.shape != self.global_state[name].shape or value.dtype != torch.float32:
                    raise ValueError(f'FedCAC checkpoint parameter shape/precision mismatch: {name}')
        rounds = state['completed_rounds']
        if not isinstance(rounds, int) or rounds < 0:
            raise ValueError('Invalid FedCAC checkpoint round')
        if set(state['critical_masks']) != (ids if rounds else set()):
            raise ValueError('FedCAC checkpoint has incompatible critical-mask clients')
        for masks in state['critical_masks'].values():
            if masks.keys() != self.global_state.keys():
                raise ValueError('FedCAC checkpoint has incompatible mask names')
            for name, value in masks.items():
                if value.dtype != torch.bool or value.shape != self.global_state[name].shape:
                    raise ValueError(f'FedCAC checkpoint mask mismatch: {name}')
        self.global_state = _cpu_snapshot(state['global_state'])
        self.personal_states = _cpu_snapshot(state['personal_states'])
        self.critical_masks = _cpu_snapshot(state['critical_masks'])
        self.completed_rounds = rounds
        self.last_collaboration = copy.deepcopy(state['last_collaboration'])
        self._pending_states, self._pending_masks, self._aggregate = {}, {}, None
        self._load(self.global_state)
