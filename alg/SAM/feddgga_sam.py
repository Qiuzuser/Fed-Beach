"""FedDG-GA–AdapterSAM†, following MediaBrain-SJTU/FedDG-GA 8d03a24.

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

Unified SAM/MedSAM uses persistent local AdamW with client-step cosine decay; legacy keeps
the released SGD/StepLR. Both retain equal initial aggregation weights and
before/after-aggregation validation feedback for NEXT-round weights.
Classification CE/accuracy become pixel BCE and image-mean segmentation Dice.
See docs/SAM_FedDG_GA_Adapter.md for paper/code differences and adaptations.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import _cpu_snapshot
from network.SAM.sam_adapter import inject_sam_adapter
from util.sam.protocol import is_unified


def adjust_ga_weights(weights, before, after, step_size):
    """Source utils/weight_adjust.py with acc replaced by Dice (higher is better).

    No mean centering: w_i <- clip(w_i - gap_i/max(abs(gap)) * step_size/M, 0, 1),
    followed by sum normalization. M is the number of visible clients.
    An all-zero gap is a no-op, avoiding the source's division by zero.
    """
    clients = list(weights)
    if not clients or set(before) != set(clients) or set(after) != set(clients):
        raise ValueError('GA feedback must cover exactly the visible clients')
    values = np.asarray([weights[c] for c in clients], dtype=np.float64)
    pre = np.asarray([before[c] for c in clients], dtype=np.float64)
    post = np.asarray([after[c] for c in clients], dtype=np.float64)
    if (not np.isfinite(values).all() or not np.isfinite(pre).all()
            or not np.isfinite(post).all() or not math.isfinite(step_size) or step_size < 0):
        raise ValueError('GA weights, scores and step size must be finite; step size must be non-negative')
    if (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError('GA weights must be non-negative and sum to one')
    gap = post - pre
    scale = float(np.max(np.abs(gap)))
    if scale == 0 or step_size == 0:
        return dict(weights)
    updated = np.clip(values - (gap / scale) * (step_size / len(clients)), 0.0, 1.0)
    if updated.sum() == 0:
        # Defensive guard for unusually large custom step sizes. Official .2
        # cannot remove all mass; retain the previous valid distribution.
        return dict(weights)
    updated /= updated.sum()
    return {c: float(updated[i]) for i, c in enumerate(clients)}


class FedDGGASAM(FedAvgSAM):
    default_hparams = {
        'lr': 1e-3, 'weight_decay': 5e-4, 'adapter_mlp_ratio': 0.25, 'adapter_scale': 0.5,
        'ga_momentum': 0.9, 'ga_step_size': 0.2, 'ga_lr_decay_at': 0.8, 'ga_lr_gamma': 0.1,
    }
    fingerprint_keys = tuple(k for k in default_hparams if k not in ('lr', 'weight_decay'))
    has_private_params = False
    uses_persistent_optimizer = True
    needs_aggregation_feedback = True

    def __init__(self, args, train_sizes):
        for key in ('lr', 'weight_decay', 'ga_step_size'):
            if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
                raise ValueError(f'{key} must be finite and non-negative')
        if not 0 <= args.ga_momentum < 1:
            raise ValueError('ga_momentum must be in [0,1)')
        if not 0 < args.ga_lr_decay_at <= 1 or not 0 < args.ga_lr_gamma <= 1:
            raise ValueError('ga_lr_decay_at and ga_lr_gamma must be in (0,1]')
        if args.iters < 1:
            raise ValueError('iters must be positive')
        super().__init__(args, train_sizes)
        self.client_weights = {c: 1.0 / len(train_sizes) for c in train_sizes}
        self.optimizer_states = {}
        self.scheduler_states = {}
        self.before_scores = {}
        self.weights_used = None
        self.last_components = {}
        self.last_ga_stats = {}

    def build_model(self, args):
        return inject_sam_adapter(super().build_model(args), args.adapter_mlp_ratio, args.adapter_scale)

    def make_optimizer(self):
        if is_unified(self.args):
            return self.unified_adamw_optimizer()
        return torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                               lr=self.args.lr, momentum=self.args.ga_momentum,
                               weight_decay=self.args.weight_decay, dampening=0, nesterov=False)

    def training_loss(self, outputs, labels):
        if getattr(self.args, 'recipe', 'legacy') == 'unified':
            return self.segmentation_loss(outputs, labels)
        # CE -> independent binary CE for overlapping OD/OC; no extra loss term.
        return F.binary_cross_entropy_with_logits(outputs, labels)

    def client_train(self, client_id, loader, round_idx):
        if self.weights_used is not None:
            raise RuntimeError('finish GA feedback before starting the next round')
        self.load_client(client_id)
        optimizer = self.make_optimizer()
        scheduler = None if self.persist_optimizer else torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, int(self.args.iters * self.args.ga_lr_decay_at)),
            gamma=self.args.ga_lr_gamma)
        if client_id in self.optimizer_states:
            optimizer.load_state_dict(self.optimizer_states[client_id])
            if scheduler is not None:
                scheduler.load_state_dict(self.scheduler_states[client_id])
        cosine = self._start_lr_schedule(client_id, loader, optimizer)
        lr_used = optimizer.param_groups[0]['lr']
        self.model.train()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            loss = self.training_loss(self.model(images), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite FedDG-GA training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if cosine is not None:
                cosine.step()
            total_loss += loss.item()
            steps += 1
        if steps == 0:
            raise ValueError('FedDG-GA client training loader is empty')
        if scheduler is not None:
            scheduler.step()  # Legacy source steps once per local epoch.
        self.model.zero_grad(set_to_none=True)
        self.optimizer_states[client_id] = _cpu_snapshot(optimizer.state_dict())
        self._finish_lr_schedule(client_id, cosine)
        if scheduler is not None:
            self.scheduler_states[client_id] = _cpu_snapshot(scheduler.state_dict())
        self.last_components[client_id] = {
            'bce': total_loss / steps, 'steps': steps, 'lr': lr_used,
            'next_lr': optimizer.param_groups[0]['lr'],
        }
        if cosine is not None:
            self.last_components[client_id].update(self.learning_rate_state()[client_id]['shared'])
        del optimizer, scheduler
        # Aggregate with the previous round's weights. They only change after
        # this round's aggregated model has been evaluated on each validation set.
        self.collect_update(client_id, self._trainable_state())
        return total_loss / steps

    def observe_client_validation(self, client_id, score):
        if client_id not in self.client_weights or client_id in self.before_scores:
            raise ValueError('GA before-aggregation feedback must identify one new visible client')
        if not math.isfinite(float(score)):
            raise ValueError('GA validation Dice must be finite')
        self.before_scores[client_id] = float(score)

    def server_aggre(self):
        if set(self.before_scores) != set(self.client_weights):
            raise RuntimeError('GA requires local validation feedback before aggregation')
        super().server_aggre()
        self.weights_used = dict(self.client_weights)

    def adjust_aggregation_weights(self, round_idx, after_scores):
        if self.weights_used is None:
            raise RuntimeError('GA requires aggregation before global validation feedback')
        # Preserve the released train_pacs_GA.py's (i-1) indexing, including the
        # initial +1/R offset. Exactly args.iters rounds, per benchmark protocol.
        step = self.args.ga_step_size - (round_idx - 1) * self.args.ga_step_size / self.args.iters
        updated = adjust_ga_weights(self.weights_used, self.before_scores, after_scores, step)
        self.last_ga_stats = {
            'weights_used': self.weights_used, 'before_val_dice': dict(self.before_scores),
            'after_val_dice': {c: float(after_scores[c]) for c in self.client_weights},
            'gaps_after_minus_before': {c: float(after_scores[c]) - self.before_scores[c]
                                        for c in self.client_weights},
            'step_size': step, 'max_weight_delta_before_clip': step / len(self.client_weights),
            'weights_next': updated, 'validation_evaluations': 2 * len(self.client_weights),
        }
        self.client_weights = updated
        self.before_scores = {}
        self.weights_used = None
        return self.last_ga_stats

    def state_dict(self):
        state = {**super().state_dict(), 'client_weights': dict(self.client_weights),
                 'optimizer_states': self.optimizer_states, 'scheduler_states': self.scheduler_states}
        if self.persist_optimizer:
            state.update(before_scores=dict(self.before_scores), weights_used=self.weights_used,
                         last_components=self.last_components, last_ga_stats=self.last_ga_stats)
        return state

    def communication_payloads(self):
        payloads = super().communication_payloads()
        if is_unified(self.args):
            # Two FP64 validation scores drive GA's server-side weight update.
            payloads = {c: (up + 16, down) for c, (up, down) in payloads.items()}
        return payloads

    def load_state_dict(self, state):
        if set(state['client_weights']) != set(self.client_weights):
            raise ValueError('GA checkpoint has different visible clients')
        self.client_weights = dict(state['client_weights'])
        # Validate the saved distribution without changing it.
        zeros = {c: 0.0 for c in self.client_weights}
        adjust_ga_weights(self.client_weights, zeros, zeros, 0)
        self.optimizer_states = _cpu_snapshot(state['optimizer_states'])
        self.scheduler_states = _cpu_snapshot(state['scheduler_states'])
        self.before_scores, self.weights_used, self._aggregate = {}, None, None
        if self.persist_optimizer:
            if self.scheduler_states:
                raise ValueError('Unified Adapter must not restore a legacy StepLR scheduler')
            self.before_scores = dict(state['before_scores'])
            self.weights_used = _cpu_snapshot(state['weights_used'])
            self.last_components = _cpu_snapshot(state['last_components'])
            self.last_ga_stats = _cpu_snapshot(state['last_ga_stats'])
        super().load_state_dict(state)
