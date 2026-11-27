"""FedAvg + GPS on original SAM parameters, under the unified Selective recipe.

One source-train-only gradient pass at the common initialization precedes all
communication rounds. Clients send signed gradient sums and image counts;
the server chooses one shared per-neuron top-K mask from the global mean.
The mask remains fixed. Decoder/head and encoder linear biases are dense.
"""
import copy
from contextlib import nullcontext
import random
import time

import numpy as np
import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_gps import SAMGPSSelector, configure_gps
from util.sam.fixed_mask_adam import FixedMaskAdamW
from util.sam.protocol import cpu_snapshot, is_unified

GPS_VERSION = 'sam_fedavg_gps_mask0_adamw_v2'


class FedAvgGPSSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': .1, 'gps_k': 1}
    fingerprint_keys = ('gps_k',)
    has_private_params = False
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        if not is_unified(args) or args.lr != 1e-4 or args.weight_decay != .1:
            raise ValueError('GPS-SAM requires unified AdamW lr=1e-4 and weight_decay=0.1')
        super().__init__(args, train_sizes)
        self.selector = SAMGPSSelector(self.model, args.gps_k)
        self.train_sizes = dict(train_sizes)
        self.selection_complete = False
        self.selected_indices = self.selected_scores = self.flat_indices = None
        self.selection_statistics = None
        self.completed_rounds = 0
        self._trained = set()
        self.last_components = {}

    def build_model(self, args):
        return configure_gps(super().build_model(args))

    def _install_selection(self, indices):
        self.selector.validate(indices)
        self.selected_indices = cpu_snapshot(indices)
        self.flat_indices = self.selector.flat_indices(self.selected_indices)
        self.selection_complete = True

    def _client_gradient_sum(self, client, loader):
        if loader.drop_last:
            raise ValueError('GPS selection must retain the last training batch')
        parameters = dict(self.model.named_parameters())
        names = list(self.selector.weight_shapes)
        gradients = {n: torch.zeros_like(self.global_state[n]) for n in names}
        examples, steps, total_loss = 0, 0, 0.
        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            loss = self.segmentation_loss(self.model(images), labels)
            batch_gradients = torch.autograd.grad(loss, [parameters[n] for n in names])
            size = images.shape[0]
            for name, grad in zip(names, batch_gradients):
                gradients[name].add_(grad.detach().cpu(), alpha=size)
            examples += size
            steps += 1
            total_loss += float(loss.detach()) * size
            del batch_gradients, loss
        if examples != self.train_sizes[client] or examples == 0:
            raise ValueError('GPS selection must visit every source training image exactly once')
        return gradients, {'images': examples, 'steps': steps, 'segmentation': total_loss/examples}

    def prepare_training(self, train_loaders, tracker=None):
        if self.selection_complete:
            return copy.deepcopy(self.selection_statistics)
        if set(train_loaders) != set(self.client_weights):
            raise ValueError('GPS selection accepts exactly the visible source training clients')
        if self.completed_rounds or self.optimizer_states:
            raise RuntimeError('GPS selection must precede all optimizer updates')
        named = dict(self.model.named_parameters())
        flags = {n: p.requires_grad for n, p in named.items()}
        modes = [(m, m.training) for m in self.model.modules()]
        rng = (torch.get_rng_state(), np.random.get_state(), random.getstate(),
               torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None)
        aggregate = {n: torch.zeros_like(self.global_state[n]) for n in self.selector.weight_shapes}
        client_stats = {}
        started = time.perf_counter()
        try:
            self._load(self.global_state)
            self.model.eval()
            for n, p in named.items():
                p.requires_grad_(n in self.selector.weight_shapes)
            for client in sorted(train_loaders):
                loader = train_loaders[client]
                generator_state = loader.generator.get_state() if loader.generator is not None else None
                if generator_state is not None:
                    loader.generator.manual_seed(self.args.seed * 1_000_003 + client * 1009 + 31337)
                try:
                    context = tracker.track_selection_client(client, self.device) if tracker else nullcontext()
                    with context:
                        sums, stats = self._client_gradient_sum(client, loader)
                    client_stats[client] = stats
                    for name in aggregate:
                        aggregate[name].add_(sums[name])
                    del sums
                    print(f'[GPS selection] client={client}, images={stats["images"]}, '
                          f'steps={stats["steps"]}', flush=True)
                finally:
                    if generator_state is not None:
                        loader.generator.set_state(generator_state)
            total = sum(s['images'] for s in client_stats.values())
            for values in aggregate.values():
                values.div_(total)
            indices, scores, diagnostics = self.selector.select(aggregate)
            self._install_selection(indices)
            self.selected_scores = scores
            self.selection_statistics = {
                'phase': 'source_training_gradients_at_initialization', 'epochs_per_client': 1,
                'clients': client_stats, 'total_images': total,
                'total_steps': sum(s['steps'] for s in client_stats.values()),
                'seconds': time.perf_counter() - started,
                'gradient_statistic': 'signed_per_image_mean; absolute_value_only_after_server_sum',
                'mask_sha256': self.selector.digest(indices), 'rows': diagnostics,
                'parameter_updates': 0, 'optimizer_steps': 0,
            }
        finally:
            self.model.zero_grad(set_to_none=True)
            for n, p in named.items():
                p.requires_grad_(flags[n])
            for module, mode in modes:
                module.training = mode
            torch.set_rng_state(rng[0])
            np.random.set_state(rng[1])
            random.setstate(rng[2])
            if rng[3] is not None:
                torch.cuda.set_rng_state(rng[3], self.device)
        return copy.deepcopy(self.selection_statistics)

    def selection_payloads(self):
        if not self.selection_complete:
            raise RuntimeError('No GPS selection is available')
        upload = 4*self.selector.selection_gradient_count + 8  # signed sums + int64 image count
        download = sum(t.numel()*t.element_size() for t in self.selected_indices.values())
        return {c: (upload, download) for c in self.client_weights}

    def _require_selection(self):
        if not self.selection_complete:
            raise RuntimeError('Run GPS source-training selection before training/evaluation')

    @torch.no_grad()
    def _load_shared(self):
        self._require_selection()
        parameters = dict(self.model.named_parameters())
        for name, values in self.global_state.items():
            if name in self.flat_indices:
                idx = self.flat_indices[name]
                parameters[name].view(-1)[idx.to(self.device)] = values.flatten()[idx].to(self.device)
            else:
                parameters[name].copy_(values)

    def load_client(self, client_id):
        self._load_shared()

    def global_model(self):
        self._load_shared()
        return self.model

    def make_optimizer(self):
        self._require_selection()
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        indices = [self.flat_indices[n].to(self.device) if n in self.flat_indices else None for n, _ in named]
        return FixedMaskAdamW([p for _, p in named], indices, lr=self.args.lr, weight_decay=self.args.weight_decay)

    def client_train(self, client_id, loader, round_idx):
        self._require_selection()
        if round_idx != self.completed_rounds or client_id in self._trained:
            raise ValueError('GPS must train each source client exactly once per round')
        self.load_client(client_id)
        optimizer = self.make_optimizer()
        if client_id in self.optimizer_states:
            optimizer.load_state_dict(self.optimizer_states[client_id])
        schedule = self._start_lr_schedule(client_id, loader, optimizer)
        self.model.train()
        total, steps = 0., 0
        for images, labels in loader:
            total += self.train_step(images.to(self.device), labels.to(self.device), optimizer,
                                     round_idx, steps, len(loader))
            schedule.step()
            steps += 1
        self.model.zero_grad(set_to_none=True)
        self.optimizer_states[client_id] = cpu_snapshot(optimizer.state_dict())
        self._finish_lr_schedule(client_id, schedule)
        packed = {}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            idx = optimizer.indices[p]
            packed[name] = (p.detach() if idx is None else p.detach().flatten().index_select(0, idx)).cpu().clone()
        del optimizer
        self.collect_update(client_id, packed)
        self.last_components[client_id] = {'bce': total/max(1, steps), 'steps': steps,
                                          **self.learning_rate_state()[client_id]['shared'],
                                          'mask_sha256': self.selection_statistics['mask_sha256']}
        return total/max(1, steps)

    def collect_update(self, client_id, update):
        self._require_selection()
        if client_id in self._trained or set(update) != set(self.global_state):
            raise ValueError('Duplicate or invalid GPS shared update')
        for n, values in update.items():
            expected = self.flat_indices[n].shape if n in self.flat_indices else self.global_state[n].shape
            if values.shape != expected:
                raise ValueError('GPS uploads must use the fixed packed coordinate layout')
        self._add_weighted(update, self.client_weights[client_id])
        self._trained.add(client_id)

    def server_aggre(self):
        if self._trained != set(self.client_weights):
            raise RuntimeError('GPS aggregation requires every visible client')
        for name, values in self._aggregate.items():
            if name in self.flat_indices:
                self.global_state[name].view(-1)[self.flat_indices[name]] = values
            else:
                self.global_state[name] = values
        self._aggregate = None
        self._trained.clear()
        self.completed_rounds += 1
        self._load_shared()

    def communication_payloads(self):
        self._require_selection()
        size = 4*(self.selector.selected_weight_count + self.selector.dense_count)
        return {c: (size, size) for c in self.client_weights}

    def parameter_activity(self):
        s = self.selector
        active = s.selected_weight_count + s.dense_count
        return {'active_parameters': active, 'gradient_candidate_parameters': s.selection_gradient_count+s.dense_count,
                'encoder_candidate_parameters': s.candidate_count, 'always_active_parameters': s.decoder_count,
                'selected_encoder_weights': s.selected_weight_count, 'always_active_encoder_biases': s.bias_count,
                'actual_encoder_fraction': (s.selected_weight_count+s.bias_count)/s.candidate_count,
                'selection_complete': self.selection_complete, 'k': s.k, 'completed_rounds': self.completed_rounds,
                'cumulative_updated_union': active if self.completed_rounds else 0,
                'optimizer_state_bytes_per_client': {
                    str(c): sum(t.numel()*t.element_size() for state in opt['state'].values()
                                for t in state.values() if torch.is_tensor(t))
                    for c, opt in self.optimizer_states.items()},
                'implementation': 'dense_forward_backward; fixed_coordinate_updates_and_packed_moments'}

    def _contract(self):
        return {'version': GPS_VERSION, 'selector': self.selector.contract(), 'train_sizes': self.train_sizes,
                'gradient_rule': 'source_training_signed_per_image_mean', 'optimizer': 'fixed_coordinate_adamw_v2',
                'training': self._training_contract()}

    def state_dict(self):
        if self._trained:
            raise RuntimeError('Save GPS method state at a complete round boundary')
        return {**super().state_dict(), 'gps_contract': self._contract(), 'selection_complete': self.selection_complete,
                'selected_indices': self.selected_indices, 'selected_scores': self.selected_scores,
                'selection_statistics': self.selection_statistics, 'completed_rounds': self.completed_rounds}

    def load_state_dict(self, state):
        if state.get('gps_contract') != self._contract() or set(state['global_state']) != set(self.global_state):
            raise ValueError('GPS checkpoint has incompatible source clients, scope or selection recipe')
        if state['selection_complete']:
            self.selector.validate(state['selected_indices'])
            statistics = state['selection_statistics']
            if statistics['mask_sha256'] != self.selector.digest(state['selected_indices']):
                raise ValueError('GPS checkpoint mask checksum mismatch')
            self._install_selection(state['selected_indices'])
        elif state['completed_rounds'] or state['optimizer_states']:
            raise ValueError('GPS trained checkpoint is missing its selection')
        else:
            self.selection_complete = False
            self.selected_indices = self.flat_indices = None
        super().load_state_dict(state)
        self.selected_scores = cpu_snapshot(state['selected_scores'])
        self.selection_statistics = copy.deepcopy(state['selection_statistics'])
        self.completed_rounds = state['completed_rounds']
        self._aggregate = None
        self._trained.clear()
