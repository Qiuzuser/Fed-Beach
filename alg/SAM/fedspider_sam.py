"""FedAvg + SPIDER adapted to native mask0 SAM segmentation.

Candidate scope equals FedLastK (encoder6 + decoder2 + complete neck).
Each AdamW step is followed by soft mixing with the immutable pretrained
anchor. Signed-gradient importance restarts each local round; client AdamW
moments and the cosine clock persist across rounds. All candidate coordinates,
including anchor-restored ones, participate in sample-weighted FedAvg.
"""
import torch

from alg.SAM.fedlastk_sam import FedLastKSAM
from util.sam.protocol import cpu_snapshot
from util.sam.spider import importance, selection_mask


class FedSPIDERSAM(FedLastKSAM):
    def __init__(self, args, train_sizes):
        super().__init__(args, train_sizes)
        self.anchor = cpu_snapshot(self.global_state)
        self.anchor_ranks = {n: importance(v) for n, v in self.anchor.items()}
        self.completed_rounds = 0
        self._trained_clients = set()
        self._workspace = None
        self.last_components = {}

    def _spider_contract(self):
        return {
            'version': 'sam_fedspider_last6_decoder2_neck_v1',
            'reference': 'WenkeHuang/SPIDER@197c934/Code/train/SPIDER.py',
            'anchor': 'immutable_pretrained_parameters',
            'importance': 'abs_sample_standardize_sigmoid_per_tensor',
            'constant_importance': 'zero_for_all_zero_else_half',
            'specialized': 'signed_gradient_sum_reset_each_client_local_round',
            'mask': 'strict_G_gt_I; G/(G+I); positive_mean_normalize; cap_one',
            'update': 'AdamW_then_mask_mix_with_pretrained_anchor_every_step',
            'gradient_clipping': False,
            'optimizer_lifecycle': 'persistent_per_client; independent_of_importance_reset',
            'aggregation': 'sample_weighted_all_candidate_coordinates_including_anchor_reversions',
            'client_weights': dict(self.client_weights),
        }

    def client_train(self, client_id, loader, round_idx):
        if (client_id not in self.client_weights or client_id in self._trained_clients
                or round_idx != self.completed_rounds or self._workspace is not None):
            raise ValueError('SPIDER requires one local epoch per visible client per round')
        if len(loader) == 0:
            raise ValueError('SPIDER requires nonempty client training data')
        params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self._workspace = {
            'params': params,
            'anchor': {n: v.to(self.device) for n, v in self.anchor.items()},
            'ranks': {n: v.to(self.device) for n, v in self.anchor_ranks.items()},
            'grad_sums': {n: torch.zeros_like(p) for n, p in params.items()},
            'steps': 0,
        }
        try:
            loss = super().client_train(client_id, loader, round_idx)
            self.last_components[client_id] = {
                'segmentation_loss': loss, 'local_steps': self._workspace['steps'],
                'last_step_selected_coordinates': self._workspace['selected'],
                'candidate_coordinates': sum(p.numel() for p in params.values()),
                'importance_accumulation': 'signed_sum_within_current_local_round',
            }
            self._trained_clients.add(client_id)
            return loss
        finally:
            self._workspace = None

    def train_step(self, images, labels, optimizer, round_idx, step, steps_per_round):
        if self._workspace is None:
            raise RuntimeError('SPIDER train_step must run within client_train')
        optimizer.zero_grad(set_to_none=True)
        loss = self.training_loss(self.model(images), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite SPIDER segmentation loss')
        loss.backward()
        work = self._workspace
        for n, p in work['params'].items():
            if p.grad is None or p.grad.dtype != torch.float32 or not torch.isfinite(p.grad).all():
                raise FloatingPointError('SPIDER requires finite FP32 candidate gradients: ' + n)
            work['grad_sums'][n].add_(p.grad.detach())
        optimizer.step()
        selected = 0
        with torch.no_grad():
            for n, p in work['params'].items():
                mask = selection_mask(work['ranks'][n], importance(work['grad_sums'][n]))
                p.mul_(mask).add_(work['anchor'][n] * (1. - mask))
                selected += int(torch.count_nonzero(mask))
        work['selected'] = selected
        work['steps'] += 1
        return loss.item()

    def server_aggre(self):
        if self._trained_clients != set(self.client_weights):
            raise RuntimeError('SPIDER aggregation requires all visible clients')
        super().server_aggre()
        self.completed_rounds += 1
        self._trained_clients.clear()

    def state_dict(self):
        if self._workspace is not None or self._trained_clients or self._aggregate is not None:
            raise RuntimeError('Save SPIDER only after complete aggregation and broadcast')
        return {**super().state_dict(), 'spider_contract': self._spider_contract(),
                'spider_anchor': self.anchor, 'completed_rounds': self.completed_rounds,
                'last_components': cpu_snapshot(self.last_components)}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get('spider_contract') != self._spider_contract():
            raise ValueError('SPIDER checkpoint method/importance/aggregation contract mismatch')
        anchor = state.get('spider_anchor')
        if not isinstance(anchor, dict) or anchor.keys() != self.anchor.keys():
            raise ValueError('SPIDER checkpoint is missing its fixed pretrained anchor')
        for n, value in anchor.items():
            if (not torch.is_tensor(value) or value.dtype != torch.float32
                    or value.shape != self.anchor[n].shape
                    or not torch.equal(value.cpu(), self.anchor[n])):
                raise ValueError('SPIDER checkpoint anchor differs from pretrained initialization: ' + n)
        rounds = state.get('completed_rounds')
        if type(rounds) is not int or rounds < 0:
            raise ValueError('SPIDER checkpoint has an invalid round counter')
        super().load_state_dict(state)
        self.completed_rounds = rounds
        self.last_components = cpu_snapshot(state.get('last_components', {}))
        self._trained_clients.clear()
        self._workspace = None
        self._aggregate = None
