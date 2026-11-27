"""FedSPU (AAAI 2025 Algorithm 1), adapted to SAM/MedSAM Selective tuning.

Original source: Selective/FedSPU/CIFAR10/{spues,spues_client,util}.py.
Keep the complete graph, resample active neuron endpoints each round, merge
only selected global coordinates into each local history, and aggregate each
coordinate over contributing clients. The optional client-exit ES is omitted
in favor of the common P_val stopping protocol. The requested persistent,
coordinate-clocked AdamW replaces the original stateless SGD.

The next round's partial download happens immediately after aggregation. P is
therefore evaluated after this download, and that exact saved mask/model pair
is used for the next local epoch. No extra resampling occurs during evaluation.
"""
import copy

import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_fedspu import SAMNeuronSelector, configure_fedspu
from util.sam.masked_adam import MaskedAdamW
from util.sam.protocol import cpu_snapshot, is_unified, FEDSPU_LR_CANDIDATES

FEDSPU_VERSION = 'sam_fedspu_mask0_adamw_v2'


class FedSPUSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': .1, 'spu_target_fraction': .5}
    fingerprint_keys = ('spu_target_fraction',)
    has_private_params = True
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        allowed_rates = FEDSPU_LR_CANDIDATES if getattr(args, 'fedspu_lr_search', False) else (1e-4,)
        if not is_unified(args) or args.lr not in allowed_rates or args.weight_decay != .1:
            raise ValueError('FedSPU-SAM requires unified AdamW and weight_decay=0.1; alternate LRs require the explicit search profile')
        super().__init__(args, train_sizes)
        self.selector = SAMNeuronSelector(self.model, args.spu_target_fraction)
        self.encoder_names = tuple(self.selector.shapes)
        self.client_states = {c: {n: self.global_state[n].clone() for n in self.encoder_names}
                              for c in self.client_weights}
        self.mask_generators = {c: torch.Generator().manual_seed(args.seed * 1_000_003 + c * 10_007 + 97)
                                for c in self.client_weights}
        self.masks = {c: self.selector.sample(g) for c, g in self.mask_generators.items()}
        self.last_training_masks = {}
        self.ever_updated = {c: {} for c in self.client_weights}
        self.ever_global = {}
        self.global_union_count = 0
        self.stats = {c: {'rounds': 0, 'active_sum': 0, 'active_max': 0, 'union': 0}
                      for c in self.client_weights}
        self.completed_rounds = 0
        self._trained = set()
        self._denominator = None
        self._active_masks_cpu = self._active_masks_device = None
        self.last_components = {}
        self.last_aggregation = {}

    def build_model(self, args):
        return configure_fedspu(super().build_model(args))

    def load_client(self, client_id):
        self._load({n: self.global_state[n] for n in self.selector.always_names})
        self._load(self.client_states[client_id])

    def personal_model(self, client_id):
        self.load_client(client_id)
        return self.model

    def make_optimizer(self):
        if self._active_masks_device is None:
            raise RuntimeError('Set the current client mask before building MaskedAdamW')
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        return MaskedAdamW([p for _, p in named], [self._active_masks_device.get(n) for n, _ in named],
                          lr=self.args.lr, betas=(.9, .999), eps=1e-8, weight_decay=self.args.weight_decay)

    def client_train(self, client_id, loader, round_idx):
        if round_idx != self.completed_rounds or client_id in self._trained:
            raise ValueError('FedSPU must train each visible client exactly once per round')
        self._active_masks_cpu = self.selector.masks(self.masks[client_id])
        self._active_masks_device = {n: m.to(self.device) for n, m in self._active_masks_cpu.items()}
        try:
            loss = super().client_train(client_id, loader, round_idx)
        finally:
            self._active_masks_cpu = self._active_masks_device = None
        self.last_components[client_id] = {
            'segmentation': loss, 'steps': len(loader),
            **self.learning_rate_state()[client_id]['shared'],
            'active_encoder_parameters': self.selector.active_count,
            'active_total_parameters': self.selector.active_count + self.selector.always_count,
            'active_encoder_fraction': self.selector.active_count / self.selector.candidate_count,
            'neuron_fraction': self.selector.rate,
            'training_mask_sha256': self.selector.digest(self.masks[client_id]),
        }
        return loss

    def collect_update(self, client_id, update):
        if client_id in self._trained:
            raise ValueError('Duplicate FedSPU client update')
        if set(update) != set(self.global_state):
            raise ValueError('FedSPU update has incompatible parameter names')
        masks = self._active_masks_cpu
        if masks is None:
            masks = self.selector.masks(self.masks[client_id])
        if self._aggregate is None:
            self._aggregate = {n: torch.zeros_like(v) for n, v in self.global_state.items()}
            self._denominator = {n: torch.zeros_like(self.global_state[n]) for n in self.encoder_names}
        weight = self.client_weights[client_id]
        self.client_states[client_id] = {n: update[n] for n in self.encoder_names}
        for name, values in update.items():
            if name not in masks:
                self._aggregate[name].add_(values, alpha=weight)
                continue
            mask = masks[name]
            # Only packed active values reach the conceptual server aggregator.
            self._aggregate[name][mask] += values[mask] * weight
            self._denominator[name][mask] += weight
            if name not in self.ever_updated[client_id]:
                self.ever_updated[client_id][name] = torch.zeros_like(mask)
            if name not in self.ever_global:
                self.ever_global[name] = torch.zeros_like(mask)
            local_seen, global_seen = self.ever_updated[client_id][name], self.ever_global[name]
            self.stats[client_id]['union'] += int((mask & ~local_seen).sum())
            self.global_union_count += int((mask & ~global_seen).sum())
            local_seen.logical_or_(mask)
            global_seen.logical_or_(mask)
        stats = self.stats[client_id]
        stats['rounds'] += 1
        stats['active_sum'] += self.selector.active_count
        stats['active_max'] = max(stats['active_max'], self.selector.active_count)
        self._trained.add(client_id)

    def server_aggre(self):
        if self._trained != set(self.client_weights):
            raise RuntimeError('FedSPU aggregation requires every visible client update')
        covered = 0
        for name in self.global_state:
            if name not in self._denominator:
                self.global_state[name] = self._aggregate[name]
                continue
            weights = self._denominator[name]
            active = weights > 0
            covered += int(active.sum())
            self.global_state[name][active] = self._aggregate[name][active] / weights[active]
        self._aggregate = self._denominator = None
        self._trained.clear()
        self.completed_rounds += 1
        self.last_training_masks = self.masks
        # Pre-fetch the next local epoch's selected coordinates, then evaluate P.
        self.masks = {c: self.selector.sample(g) for c, g in self.mask_generators.items()}
        for c, selection in self.masks.items():
            for name, mask in self.selector.masks(selection).items():
                self.client_states[c][name][mask] = self.global_state[name][mask]
        self.last_aggregation = {
            'round': self.completed_rounds, 'covered_encoder_coordinates': covered,
            'aggregation': 'sample_weighted_over_active_contributors',
            'uncovered_server_coordinates': 'retain_previous_global',
            'personal_evaluation': 'after_next_epoch_partial_download',
            'next_mask_sha256': {c: self.selector.digest(s) for c, s in self.masks.items()},
        }
        self._load(self.global_state)

    def communication_payloads(self):
        values = 4 * (self.selector.active_count + self.selector.always_count)
        # FP32 values plus explicit int64 neuron indices, in both directions.
        # Initial pretrained model distribution is excluded, as in other methods.
        return {c: (values + self.selector.index_bytes(self.last_training_masks.get(c, self.masks[c])),
                    values + self.selector.index_bytes(self.masks[c])) for c in self.client_weights}

    def parameter_activity(self):
        active = self.selector.active_count + self.selector.always_count
        return {'active_parameters': active,
                'gradient_candidate_parameters': self.selector.candidate_count + self.selector.always_count,
                'encoder_candidate_parameters': self.selector.candidate_count,
                'always_active_parameters': self.selector.always_count,
                'requested_encoder_fraction': self.selector.target_fraction,
                'actual_encoder_fraction': self.selector.active_count / self.selector.candidate_count,
                'calibrated_neuron_fraction': self.selector.rate,
                'completed_rounds': self.completed_rounds,
                'global_cumulative_encoder_union': self.global_union_count,
                'client_statistics': {
                    str(c): {**s, 'mean_active_encoder': s['active_sum'] / max(1, s['rounds']),
                             'total_cumulative_union': s['union'] + (self.selector.always_count if s['rounds'] else 0)}
                    for c, s in self.stats.items()},
                'optimizer_state_bytes_per_client': {
                    str(c): sum(t.numel() * t.element_size() for state in opt['state'].values()
                                for t in state.values() if torch.is_tensor(t))
                    for c, opt in self.optimizer_states.items()},
                'implementation': 'dense_forward_backward_with_masked_coordinate_updates'}

    def evaluation_payloads(self):
        """Send the remaining global coordinates for temporary G evaluation.

        The next-epoch active coordinates and effective mask0 decoder were already
        broadcast. Downloading the complement reconstructs the current server
        model without overwriting the private history used for P or training.
        """
        remaining = 4 * (self.selector.candidate_count - self.selector.active_count)
        return {c: (0, remaining) for c in self.client_weights}

    def _contract(self):
        return {'version': FEDSPU_VERSION, 'selector': self.selector.contract(),
                'client_weights': self.client_weights, 'optimizer': 'persistent_coordinate_adamw_v2',
                'broadcast': 'next_round_mask_at_previous_round_end'}

    def state_dict(self):
        if self._trained:
            raise RuntimeError('Save FedSPU checkpoints after aggregation and partial broadcast')
        return {**super().state_dict(), 'fedspu_contract': self._contract(),
                'client_states': self.client_states, 'masks': self.masks,
                'last_training_masks': self.last_training_masks,
                'mask_rng': {c: g.get_state().clone() for c, g in self.mask_generators.items()},
                'completed_rounds': self.completed_rounds, 'stats': self.stats,
                'ever_updated': self.ever_updated, 'ever_global': self.ever_global,
                'global_union_count': self.global_union_count}

    def load_state_dict(self, state):
        if state.get('fedspu_contract') != self._contract():
            raise ValueError('FedSPU checkpoint has incompatible scope, neurons, clients or optimizer')
        if set(state['global_state']) != set(self.global_state):
            raise ValueError('FedSPU global parameter layout mismatch')
        for key in ('client_states', 'masks', 'mask_rng', 'stats', 'ever_updated'):
            if set(state[key]) != set(self.client_weights):
                raise ValueError('FedSPU checkpoint has different visible clients')
        for c, values in state['client_states'].items():
            if set(values) != set(self.encoder_names):
                raise ValueError('FedSPU private history layout mismatch')
            self.selector.validate(state['masks'][c])
        super().load_state_dict(state)
        self.client_states = cpu_snapshot(state['client_states'])
        self.masks = cpu_snapshot(state['masks'])
        self.last_training_masks = cpu_snapshot(state['last_training_masks'])
        self.stats = copy.deepcopy(state['stats'])
        self.ever_updated = cpu_snapshot(state['ever_updated'])
        self.ever_global = cpu_snapshot(state['ever_global'])
        self.global_union_count = state['global_union_count']
        self.completed_rounds = state['completed_rounds']
        for c, generator in self.mask_generators.items():
            generator.set_state(state['mask_rng'][c].cpu())
        self._aggregate = self._denominator = None
        self._trained.clear()
