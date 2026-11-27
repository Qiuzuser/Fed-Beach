"""FedAvg + Late FT-SAM: original late encoder blocks and segmentation decoder.

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

Fundus recipe from Selective/FedFMS train_fed_sam_ft.py (ad32ae2): Adam
lr=1e-4, betas=(.9,.999), eps=1e-8, wd=0; BCE positive weight 2; no
scheduler/clipping. Each client's Adam state persists across communication
rounds. FedAvg uses visible training sample counts, as in the supplied paper.
"""
import math

import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import _cpu_snapshot
from network.SAM.sam_selective import configure_late_ft


class FedAvgLateFTSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': 0.0,
                       'lateft_last_k': 6, 'lateft_pos_weight': 2.0}
    fingerprint_keys = ('lateft_last_k', 'lateft_pos_weight')
    has_private_params = False
    uses_persistent_optimizer = True
    scope_version = 'sam_vit_b_late_original_blocks_decoder_v1'

    def __init__(self, args, train_sizes):
        if not math.isfinite(args.lateft_pos_weight) or args.lateft_pos_weight <= 0:
            raise ValueError('lateft_pos_weight must be finite and positive')
        super().__init__(args, train_sizes)
        self.optimizer_states = {}
        self.last_components = {}

    def build_model(self, args):
        return configure_late_ft(super().build_model(args), args.lateft_last_k)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        return torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.args.lr, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        if getattr(self.args, 'recipe', 'legacy') == 'unified':
            return self.segmentation_loss(outputs, labels)
        return F.binary_cross_entropy_with_logits(
            outputs, labels, pos_weight=outputs.new_tensor(self.args.lateft_pos_weight))

    def client_train(self, client_id, loader, round_idx):
        if self.persist_optimizer:
            loss = super().client_train(client_id, loader, round_idx)
            self.last_components[client_id] = {
                'bce': loss, 'steps': len(loader),
                **self.learning_rate_state()[client_id]['shared']}
            return loss
        self.load_client(client_id)
        optimizer = self.make_optimizer()
        if client_id in self.optimizer_states:
            optimizer.load_state_dict(self.optimizer_states[client_id])
        self.model.train()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            total_loss += self.train_step(images, labels, optimizer, round_idx, steps, len(loader))
            steps += 1
        self.model.zero_grad(set_to_none=True)
        # Non-active clients' optimizer states stay on CPU, outside client GPU peaks.
        self.optimizer_states[client_id] = _cpu_snapshot(optimizer.state_dict())
        self.last_components[client_id] = {
            'bce': total_loss / max(steps, 1), 'steps': steps,
            'lr': optimizer.param_groups[0]['lr'],
        }
        del optimizer
        self.collect_update(client_id, self._trainable_state())
        return total_loss / max(steps, 1)

    def _contract(self):
        return {'version': self.scope_version, 'last_k': self.args.lateft_last_k,
                'trainable_names': list(self.global_state)}

    def state_dict(self):
        state = {**super().state_dict(), 'optimizer_states': self.optimizer_states,
                 'lateft_contract': self._contract()}
        if self.persist_optimizer:
            state['last_components'] = self.last_components
        return state

    def load_state_dict(self, state):
        if state.get('lateft_contract') != self._contract():
            raise ValueError('Late FT checkpoint has a different trainable parameter scope')
        if set(state['global_state']) != set(self.global_state):
            raise ValueError('Late FT checkpoint parameter keys do not match the selected scope')
        if not set(state['optimizer_states']).issubset(self.client_weights):
            raise ValueError('Late FT checkpoint contains optimizer state for a non-visible client')
        self.optimizer_states = _cpu_snapshot(state['optimizer_states'])
        if self.persist_optimizer:
            self.last_components = _cpu_snapshot(state['last_components'])
        super().load_state_dict(state)
