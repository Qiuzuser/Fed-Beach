"""Selective Layer FT and vision-only CLIP-AST under the unified protocol."""
from contextlib import nullcontext
import math
import time

import torch
from torch.nn import functional as F

from alg.CLIP.unified import UnifiedFederatedCLIP
from util.clip.protocol import cpu_snapshot, seed_for
from util.common.layer_selection import choose_layers


class UnifiedSelectiveFederation(UnifiedFederatedCLIP):
    def __init__(self, args, train_sizes, model=None, identity=None):
        super().__init__(args, train_sizes, model, identity)
        if set(self.parameters) != set(self.model.candidate_names):
            raise ValueError('Selective candidates must be exactly the original vision blocks')
        self.is_ast = args.alg == 'clipast'
        self.selected = {c: [] for c in self.weights}
        self.prepared_round = -1
        self.ever = {c: set() for c in self.weights}
        self.active_sum = {c: 0 for c in self.weights}
        self.active_max = {c: 0 for c in self.weights}
        self.last_optimizer_stats = {}
        self.probe_stats = {c: {'images': 0, 'batches': 0, 'seconds': 0.} for c in self.weights}
        self.teacher_images = {c: 0 for c in self.weights}
        self.selection_phase = {}
        self.last_selection = {}
        self.last_payload = {c: (0, 0) for c in self.weights}
        self._denominator = {}

    def _count(self, names):
        return sum(self.parameters[n].numel() for n in names)

    def _loader_epoch(self, loader, client, phase, round_idx, epoch):
        if hasattr(loader.dataset, 'set_epoch'):
            # Distinct augmentation and ordering streams for extra passes.
            phase_round = round_idx + 1 if phase == 'train' else -round_idx - (1 if phase == 'probe' else 100001)
            loader.dataset.set_epoch(phase_round, epoch)
        if loader.generator is not None:
            parts = ('shuffle', round_idx + 1, epoch, client)
            loader.generator.manual_seed(seed_for(self.args.seed, *parts) if phase == 'train'
                                         else seed_for(self.args.seed, phase, *parts))

    def _probe(self, client, loader, round_idx):
        self.load(self.shared)
        self.model.select_parameters(self.model.candidate_names)
        self.model.train()
        self._loader_epoch(loader, client, 'probe', round_idx, 0)
        scores = torch.zeros(len(self.model.candidate_blocks), dtype=torch.float64)
        images_seen = batches = 0
        started = time.perf_counter()
        try:
            for images, labels in loader:
                self.model.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    loss = F.cross_entropy(self.model(images.to(self.device, dtype=torch.float32)),
                                           labels.to(self.device, dtype=torch.long),
                                           weight=None, reduction='mean', label_smoothing=0.)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite layer-probe loss')
                loss.backward()
                for index, names in self.model.candidate_blocks.items():
                    squared = sum(self.parameters[n].grad.detach().square().sum()
                                  for n in names if self.parameters[n].grad is not None)
                    scores[index] += float(squared)
                images_seen += len(labels)
                batches += 1
        finally:
            self.model.select_parameters([])
        if images_seen != self.train_sizes[client] or not torch.isfinite(scores).all():
            raise ValueError('Layer probing must visit the complete visible training set')
        stats = {'images': images_seen, 'batches': batches, 'seconds': time.perf_counter() - started}
        for key, value in stats.items():
            self.probe_stats[client][key] += value
        return scores.tolist(), stats

    def _optimize(self, client, loader, round_idx, names, search=False):
        self.model.select_parameters(names)
        self.model.train()
        phase = 'ast_selection' if search else 'train'
        torch.manual_seed(seed_for(self.args.seed, phase, 'model', round_idx + 1, client))
        lr_first = self.args.lr if search else self.learning_rate(client)
        optimizer = torch.optim.AdamW([self.parameters[n] for n in names], lr=lr_first,
                                     betas=(.9, .999), eps=1e-4, weight_decay=self.args.weight_decay)
        totals = {}
        examples = updates = 0
        epochs = 1 if search else self.args.local_epochs
        started = time.perf_counter()
        for epoch in range(epochs):
            self._loader_epoch(loader, client, phase, round_idx, epoch)
            for images, labels in loader:
                self.model.zero_grad(set_to_none=True)
                images, labels = images.to(self.device, dtype=torch.float32), labels.to(self.device, dtype=torch.long)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    loss, components = self.model.training_objective(images, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite Selective loss')
                loss.backward()
                optimizer.step()
                updates += 1
                if search:
                    lr_next = self.args.lr * (1 + math.cos(math.pi * min(updates, self.epoch_steps[client]) / self.epoch_steps[client])) / 2
                else:
                    self.steps[client] += 1
                    lr_next = self.learning_rate(client)
                for group in optimizer.param_groups:
                    group['lr'] = lr_next
                examples += len(labels)
                for name, value in components.items():
                    totals[name] = totals.get(name, 0.) + float(value.detach()) * len(labels)
        if examples != self.train_sizes[client] * epochs:
            raise ValueError('Selective local epoch did not visit every training image')
        if self.is_ast:
            self.teacher_images[client] += examples
        scores = {}
        if search:
            for name in self.model.candidate_names:
                moment = optimizer.state[self.parameters[name]]['exp_avg_sq']
                scores[name] = float((1. / (moment.sqrt() + 1e-4)).mean())
            if not all(math.isfinite(value) for value in scores.values()):
                raise FloatingPointError('Nonfinite AST adaptive score')
        optimizer_stats = {'updates': updates, 'state_tensor_bytes': sum(
            v.numel() * v.element_size() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)),
            'moment_steps': sorted({int(state['step']) for state in optimizer.state.values()}),
            'discarded_at_phase_end': True}
        self.model.zero_grad(set_to_none=True)
        del optimizer
        stats = {**{n: v / examples for n, v in totals.items()}, 'images': examples, 'updates': updates,
                 'lr_first': lr_first, 'lr_next': lr_next, 'seconds': time.perf_counter() - started,
                 'cumulative_steps': self.steps[client], 'active_parameters': self._count(names),
                 'optimizer': optimizer_stats}
        return scores, stats

    def prepare_round(self, round_idx, loaders, costs=None):
        if set(loaders) != set(self.weights) or round_idx != self.completed_rounds or self._trained:
            raise ValueError('Prepare exactly the current visible-client round')
        if self.prepared_round == round_idx:
            return
        track = lambda c: costs.client(c, self.device) if costs is not None else nullcontext()
        if self.is_ast:
            if not self.selection_phase:
                rows, records = {}, {}
                for client, loader in loaders.items():
                    with track(client):
                        self.load(self.shared)
                        rows[client], records[client] = self._optimize(
                            client, loader, round_idx, self.model.candidate_names, search=True)
                        self.load(self.shared)  # discard selection weights, including the last client
                # Aggregate per-tensor scores, never moments or already-ranked indices.
                scores = {n: sum(rows[c][n] * self.weights[c] for c in self.weights)
                          for n in self.model.candidate_names}
                selected = sorted(n for group in self.model.candidate_blocks.values()
                                  for n in sorted(group, key=lambda n: scores[n])[-6:])
                self.selected = {c: list(selected) for c in self.weights}
                self.selection_phase = {'epochs_per_client': 1, 'clients': records, 'client_scores': rows,
                                        'weighted_scores': scores, 'selected_names': selected,
                                        'candidate_parameters': self._count(self.parameters),
                                        'upload_bytes_per_client': 4 * len(scores),
                                        'download_bytes_per_client': 8 * len(selected),
                                        'weights_restored': True, 'optimizer_discarded': True,
                                        'formal_steps_after_selection': dict(self.steps)}
            self.last_selection = {'round': round_idx + 1, 'selected_names': self.selected}
            if round_idx == 0:
                self.last_selection['selection_phase'] = cpu_snapshot(self.selection_phase)
        else:
            rows, records = {}, {}
            for client, loader in loaders.items():
                with track(client):
                    rows[client], records[client] = self._probe(client, loader, round_idx)
            choices = choose_layers([rows[c] for c in self.weights], [1] * len(self.weights), 10.)
            self.selected = {c: [n for block in choice for n in self.model.candidate_blocks[block]]
                             for c, choice in zip(self.weights, choices)}
            self.last_selection = {'round': round_idx + 1, 'scores': rows, 'probe': records,
                                   'selected_blocks': dict(zip(self.weights, choices)), 'balance': 10.}
        self.load(self.shared)
        self.model.select_parameters([])
        self.prepared_round = round_idx

    def client_train(self, client, loader, round_idx):
        if (round_idx != self.completed_rounds or self.prepared_round != round_idx
                or client not in self.weights or client in self._trained):
            raise ValueError('Prepare the round and train each visible client once')
        self.load(self.shared)
        names = self.selected[client]
        _, stats = self._optimize(client, loader, round_idx, names)
        self.last_optimizer_stats[client] = {'round': round_idx + 1, **stats['optimizer']}
        if self._aggregate is None:
            self._aggregate = {}
        for name in names:
            value = self.parameters[name].detach().cpu()
            if name not in self._aggregate:
                self._aggregate[name] = value.clone() * self.weights[client]
                self._denominator[name] = self.weights[client]
            else:
                self._aggregate[name].add_(value, alpha=self.weights[client])
                self._denominator[name] += self.weights[client]
        self.ever[client].update(names)
        self.active_sum[client] += self._count(names)
        self.active_max[client] = max(self.active_max[client], self._count(names))
        self._trained.add(client)
        return stats

    def aggregate(self):
        if self._trained != set(self.weights):
            raise ValueError('Aggregation requires all visible clients')
        updated = sorted(self._aggregate)
        for name in updated:
            self.shared[name] = self._aggregate[name] / self._denominator[name]
        download = 4 * self._count(updated)
        for client in self.weights:
            up, down = 4 * self._count(self.selected[client]), download
            if self.is_ast and self.completed_rounds == 0:
                up += self.selection_phase['upload_bytes_per_client']
                down += self.selection_phase['download_bytes_per_client']
            elif not self.is_ast:
                up += 4 * len(self.model.candidate_blocks)
                union_blocks = len({b for row in self.last_selection['selected_blocks'].values() for b in row})
                down += 8 * (1 + union_blocks)  # local selection and broadcast block indices
            self.last_payload[client] = (up, down)
        self.last_selection.update(updated_names=updated, broadcast='union_to_every_visible_client',
                                   upload_download_bytes=dict(self.last_payload))
        self._aggregate = None
        self._denominator = {}
        self._trained.clear()
        self.completed_rounds += 1
        self.model.select_parameters([])
        self.load(self.shared)

    def payloads(self, evaluation=False):
        return {c: (0, 0) for c in self.weights} if evaluation else dict(self.last_payload)

    def round_record(self):
        return cpu_snapshot(self.last_selection)

    def parameter_activity(self):
        active = {c: self._count(names) for c, names in self.selected.items()}
        teacher = getattr(self.model, 'teacher_visual', None)
        return {'active_parameters': max(active.values(), default=0),
                'shared_active_parameters': max(active.values(), default=0), 'private_active_parameters': 0,
                'candidate_parameters': self._count(self.parameters), 'candidate_tensors': len(self.parameters),
                'cumulative_global_union': self._count(set().union(*self.ever.values())),
                'clients': {c: {'active_parameters': active[c], 'active_mean': self.active_sum[c] / max(self.completed_rounds, 1),
                                'active_max': self.active_max[c], 'union': self._count(self.ever[c])} for c in self.weights},
                'probe': cpu_snapshot(self.probe_stats),
                'selection_phase': {k: cpu_snapshot(v) for k, v in self.selection_phase.items()
                                    if k not in ('client_scores', 'weighted_scores', 'selected_names')},
                'teacher_parameters': sum(p.numel() for p in teacher.parameters()) if teacher is not None else 0,
                'teacher_forward_images': dict(self.teacher_images),
                'optimizer_lifecycle': 'recreated_each_client_round',
                'last_optimizer_statistics': cpu_snapshot(self.last_optimizer_stats)}

    def contract(self):
        return {**super().contract(), 'selective_version': 'vision_16_original_tensors_v1',
                'candidate_blocks': self.model.candidate_blocks, 'optimizer_eps': 1e-4,
                'optimizer_lifecycle': 'per_round_reset', 'layer_budget': 1, 'layer_balance': 10.,
                'probe_batches': 'all', 'ast_top_k': 6, 'ast_search_epochs': 1,
                'ast_consistency': {'image': 1., 'text': 0., 'logit': 1., 'KL_divisor': 'B*C'}}

    def state_dict(self):
        if self._trained or self.prepared_round != self.completed_rounds - 1:
            raise RuntimeError('Selective checkpoint requires completed aggregation and broadcast')
        return {'contract': self.contract(), 'shared': self.shared, 'steps': dict(self.steps),
                'completed_rounds': self.completed_rounds, 'optimizer_states': {}, 'selected': self.selected,
                'ever': {c: sorted(names) for c, names in self.ever.items()},
                'active_sum': self.active_sum, 'active_max': self.active_max,
                'selection_phase': self.selection_phase, 'last_selection': self.last_selection,
                'probe_stats': self.probe_stats, 'teacher_images': self.teacher_images,
                'last_optimizer_stats': self.last_optimizer_stats, 'last_payload': self.last_payload,
                'auxiliary': self.model.auxiliary_state_dict()}

    def load_state_dict(self, state):
        if state['contract'] != self.contract() or state['optimizer_states']:
            raise ValueError('Incompatible Selective candidate, optimizer or selection protocol')
        if set(state['shared']) != set(self.parameters):
            raise ValueError('Selective candidate state differs')
        for name, value in state['shared'].items():
            if value.shape != self.parameters[name].shape or value.dtype != torch.float32:
                raise ValueError('Invalid Selective parameter shape or precision')
        for key in ('steps', 'selected', 'ever', 'active_sum', 'active_max', 'probe_stats', 'teacher_images', 'last_payload'):
            if set(state[key]) != set(self.weights):
                raise ValueError('Selective checkpoint includes missing or held-out clients')
        for names in state['selected'].values():
            if not set(names).issubset(self.parameters):
                raise ValueError('Invalid saved parameter selection')
        for key in ('shared', 'steps', 'selected', 'active_sum', 'active_max', 'selection_phase',
                    'last_selection', 'probe_stats', 'teacher_images', 'last_optimizer_stats', 'last_payload'):
            setattr(self, key, cpu_snapshot(state[key]))
        self.ever = {c: set(names) for c, names in state['ever'].items()}
        self.completed_rounds = int(state['completed_rounds'])
        self.prepared_round = self.completed_rounds - 1
        self._aggregate, self._denominator = None, {}
        self._trained.clear()
        self.model.load_auxiliary_state_dict(state['auxiliary'])
        self.model.select_parameters([])
        self.load(self.shared)
