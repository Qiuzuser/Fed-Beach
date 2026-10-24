"""FedOMG + Late FT-SAM, from skydvn/FedOMG e1ddcca's PACS DG release.

Only selected original SAM blocks and the segmentation decoder/head participate
in local SGD and the server's matching-gradient solve. The release premultiplies
client deltas by sample weights, then uses their mean inside OMG; we retain this
normalization and its global_lr=.5 default. See docs/SAM_FedOMG_LateFT.md for the
paper/code differences and the training-only sample-weight adaptation.
"""
import copy
import math
import time

import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import _cpu_snapshot
from network.SAM.sam_selective import configure_late_ft


def omg_direction(weighted_updates, radius):
    """Released OMG solve, on detached FP32 CPU rows [visible clients, |T|].

    Optimize M simplex logits, evaluating 21 iterates after 20 SGD steps. Keep
    the best iterate, the source's epsilons, 1/M term and 1/(1+radius**2) scaling.
    The high-dimensional client updates never receive server autograd graphs.
    """
    if not math.isfinite(radius) or radius < 0:
        raise ValueError('OMG radius must be finite and non-negative')
    if (weighted_updates.ndim != 2 or min(weighted_updates.shape) < 1
            or weighted_updates.dtype != torch.float32):
        raise ValueError('OMG updates must be a non-empty FP32 matrix')
    grads = weighted_updates.detach().cpu()
    if not torch.isfinite(grads).all():
        raise FloatingPointError('Non-finite OMG client updates')
    num_tasks = grads.shape[0]
    gram = grads.mm(grads.t())
    scale = (torch.diag(gram) + 1e-4).sqrt().mean()
    gram = gram / scale.pow(2)
    gram_mean = gram.mean(1, keepdims=True)
    mean_norm_squared = gram_mean.mean(0, keepdims=True)
    c = (mean_norm_squared + 1e-4).sqrt() * radius
    solver_lr = 50 if num_tasks == 50 else 25

    with torch.enable_grad():
        logits = torch.zeros(num_tasks, 1, requires_grad=True)
        optimizer = torch.optim.SGD([logits], lr=solver_lr, momentum=0.5)
        best_logits, best_objective, initial_objective = None, math.inf, None
        for i in range(21):
            optimizer.zero_grad()
            weights = torch.softmax(logits, 0)
            objective = (weights.t().mm(gram_mean)
                         + c * (weights.t().mm(gram).mm(weights) + 1e-4).sqrt())
            value = objective.item()
            if not math.isfinite(value):
                raise FloatingPointError('Non-finite OMG server objective')
            if i == 0:
                initial_objective = value
            if value < best_objective:
                best_objective, best_logits = value, logits.detach().clone()
            if i < 20:
                objective.backward()
                optimizer.step()

    with torch.no_grad():
        weights = torch.softmax(best_logits, 0)
        weighted_norm = (weights.t().mm(gram).mm(weights) + 1e-4).sqrt()
        multiplier = c.view(-1) / (weighted_norm + 1e-4)
        coefficients = (1 / num_tasks + weights * multiplier).view(-1)
        direction = (coefficients[:, None] * grads).sum(0) / (1 + radius ** 2)
        if not torch.isfinite(direction).all():
            raise FloatingPointError('Non-finite OMG server direction')
        details = {
            'simplex_weights': weights.flatten().tolist(),
            'weighted_row_coefficients': (coefficients / (1 + radius ** 2)).tolist(),
            'objective_initial': initial_objective, 'objective_best': best_objective,
            'gram_scale': float(scale), 'normalized_gram': gram.tolist(),
            'direction_norm': float(torch.linalg.vector_norm(direction)),
            'solver_steps': 20, 'objective_evaluations': 21,
            'solver_lr': solver_lr, 'solver_momentum': 0.5, 'radius': radius,
        }
    return direction, details


class FedOMGLateFTSAM(FedAvgSAM):
    default_hparams = {
        'lr': 1e-3, 'weight_decay': 5e-4, 'lateft_last_k': 6,
        'omg_momentum': 0.9, 'omg_global_lr': 0.5, 'omg_c': 0.5,
        'omg_lr_decay_at': 0.8, 'omg_lr_gamma': 0.1,
    }
    fingerprint_keys = tuple(k for k in default_hparams if k not in ('lr', 'weight_decay'))
    has_private_params = False
    scope_version = 'fedomg_sam_lateft_source_weighted_rows_v1'

    def __init__(self, args, train_sizes):
        for key in ('lr', 'weight_decay', 'omg_global_lr', 'omg_c'):
            if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
                raise ValueError(f'{key} must be finite and non-negative')
        if not 0 <= args.omg_momentum < 1:
            raise ValueError('omg_momentum must be in [0,1)')
        if not 0 < args.omg_lr_decay_at <= 1 or not 0 < args.omg_lr_gamma <= 1:
            raise ValueError('omg_lr_decay_at and omg_lr_gamma must be in (0,1]')
        if args.iters < 1 or not train_sizes or any(n <= 0 for n in train_sizes.values()):
            raise ValueError('FedOMG needs positive training sizes and training rounds')
        super().__init__(args, train_sizes)
        self.optimizer_states = {}
        self.scheduler_states = {}
        self.completed_rounds = 0
        self.last_components = {}
        self.last_aggregation = {}
        self._pending_deltas = {}

    def build_model(self, args):
        return configure_late_ft(super().build_model(args), args.lateft_last_k)

    def make_optimizer(self):
        return torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                               lr=self.args.lr, momentum=self.args.omg_momentum,
                               weight_decay=self.args.weight_decay, dampening=0, nesterov=False)

    def training_loss(self, outputs, labels):
        if getattr(self.args, 'recipe', 'legacy') == 'unified':
            return self.segmentation_loss(outputs, labels)
        # Classification CE -> independent binary CE for the overlapping OD/OC.
        return F.binary_cross_entropy_with_logits(outputs, labels)

    def client_train(self, client_id, loader, round_idx):
        if round_idx != self.completed_rounds:
            raise ValueError('FedOMG round does not match the saved optimizer/scheduler state')
        if client_id not in self.client_weights or client_id in self._pending_deltas:
            raise ValueError('FedOMG trains each visible client exactly once per round')
        self.load_client(client_id)
        optimizer = self.make_optimizer()
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, int(self.args.iters * self.args.omg_lr_decay_at)),
            gamma=self.args.omg_lr_gamma)
        if client_id in self.optimizer_states:
            optimizer.load_state_dict(self.optimizer_states[client_id])
            scheduler.load_state_dict(self.scheduler_states[client_id])
        lr_used = optimizer.param_groups[0]['lr']
        self.model.train()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            loss = self.training_loss(self.model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite FedOMG training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        if steps == 0:
            raise ValueError('FedOMG client training loader is empty')
        scheduler.step()  # Once per local epoch, with one epoch/round in this benchmark.
        self.model.zero_grad(set_to_none=True)
        self.optimizer_states[client_id] = _cpu_snapshot(optimizer.state_dict())
        self.scheduler_states[client_id] = _cpu_snapshot(scheduler.state_dict())
        self.last_components[client_id] = {
            'bce': total_loss / steps, 'steps': steps, 'lr': lr_used,
            'next_lr': optimizer.param_groups[0]['lr'],
        }
        del optimizer, scheduler
        self.collect_update(client_id, self._trainable_state())
        return total_loss / steps

    def collect_update(self, client_id, update):
        if client_id not in self.client_weights or client_id in self._pending_deltas:
            raise ValueError('FedOMG update must come once from each visible client')
        self._validate_parameters(update)
        # Source FedOMG wrapper: weight BEFORE OMG; its inner mean still divides by M.
        self._pending_deltas[client_id] = torch.cat([
            ((update[n].detach().cpu() - v) * self.client_weights[client_id]).flatten()
            for n, v in self.global_state.items()])

    def server_aggre(self):
        if set(self._pending_deltas) != set(self.client_weights):
            raise RuntimeError('FedOMG aggregation requires all visible client updates')
        started = time.perf_counter()
        ids = list(self.client_weights)
        rows = torch.stack([self._pending_deltas[c] for c in ids])
        direction, details = omg_direction(rows, self.args.omg_c)
        # Retain the source operation order: global + global_lr * OMG(rows).
        new_global, offset = {}, 0
        for name, value in self.global_state.items():
            size = value.numel()
            new_global[name] = value + self.args.omg_global_lr * direction[offset:offset + size].view_as(value)
            offset += size
        self._validate_parameters(new_global)
        self.global_state = new_global
        self.completed_rounds += 1
        self.last_aggregation = {
            **details, 'round': self.completed_rounds, 'clients': ids,
            'sample_weights': dict(self.client_weights), 'global_lr': self.args.omg_global_lr,
            'effective_delta_coefficients': {
                c: self.args.omg_global_lr * self.client_weights[c] * details['weighted_row_coefficients'][i]
                for i, c in enumerate(ids)},
            'normalization': 'source: sample-weighted rows, inner 1/M, divisor 1+c^2',
            'seconds': time.perf_counter() - started, 'device': 'cpu',
        }
        self._pending_deltas = {}
        self._load(self.global_state)

    def _validate_parameters(self, values):
        if values.keys() != self.global_state.keys():
            raise ValueError('FedOMG has missing or out-of-scope parameter names')
        for name, value in values.items():
            if value.dtype != torch.float32 or value.shape != self.global_state[name].shape:
                raise ValueError(f'FedOMG parameter shape/precision mismatch: {name}')
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'Non-finite FedOMG parameter: {name}')

    def _contract(self):
        return {'version': self.scope_version, 'trainable_names': list(self.global_state),
                'sample_weights': dict(self.client_weights), 'iters': self.args.iters,
                'hparams': {k: getattr(self.args, k) for k in self.default_hparams}}

    def state_dict(self):
        if self._pending_deltas:
            raise RuntimeError('FedOMG checkpoints require a completed aggregation/broadcast round')
        return {'global_state': self.global_state, 'optimizer_states': self.optimizer_states,
                'scheduler_states': self.scheduler_states, 'completed_rounds': self.completed_rounds,
                'fedomg_contract': self._contract()}

    def load_state_dict(self, state):
        if state.get('fedomg_contract') != self._contract():
            raise ValueError('FedOMG checkpoint has different scope, clients or hyperparameters')
        self._validate_parameters(state['global_state'])
        rounds = state['completed_rounds']
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ValueError('Invalid FedOMG checkpoint round')
        expected_clients = set(self.client_weights) if rounds else set()
        if (set(state['optimizer_states']) != expected_clients
                or set(state['scheduler_states']) != expected_clients):
            raise ValueError('FedOMG checkpoint is missing visible optimizer/scheduler states')
        for scheduler in state['scheduler_states'].values():
            if scheduler['last_epoch'] != rounds:
                raise ValueError('FedOMG scheduler does not match the checkpoint round')
        self.global_state = _cpu_snapshot(state['global_state'])
        self.optimizer_states = _cpu_snapshot(state['optimizer_states'])
        self.scheduler_states = copy.deepcopy(state['scheduler_states'])
        self.completed_rounds = rounds
        self._pending_deltas, self.last_components, self.last_aggregation = {}, {}, {}
        self._load(self.global_state)
