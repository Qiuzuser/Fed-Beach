"""FedAvg–AdapterSAM†：Med-SA 的 2+3 插入布局与 FedFMS 的眼底优化配方。

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

参考本地 FedFMS ad32ae2：Adam lr=1e-4、betas=(.9,.999)、eps=1e-8、wd=0，
无调度或梯度裁剪；BCEWithLogitsLoss(pos_weight=2)。客户端 Adam 状态跨轮保留。
全部 Adapter 和输出头按可见训练图像数加权聚合，广播后 P=G，无私有模型参数。
原始 SAM 始终冻结、非量化 FP32；零提示与统一 G/P/U 评估沿用 SAM 主循环。
"""
import math

import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_adapter import inject_sam_adapter


def _cpu_snapshot(value):
    """非活动客户端的 Adam 状态放到 CPU，避免污染下一客户端的训练峰值显存。"""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(item) for item in value)
    return value


class FedAvgAdapterSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-4, 'weight_decay': 0.0, 'adapter_mlp_ratio': 0.25,
                       'adapter_scale': 0.5, 'adapter_pos_weight': 2.0}
    fingerprint_keys = ('adapter_mlp_ratio', 'adapter_scale', 'adapter_pos_weight')
    has_private_params = False
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        if not math.isfinite(args.adapter_pos_weight) or args.adapter_pos_weight <= 0:
            raise ValueError('adapter_pos_weight must be finite and positive')
        super().__init__(args, train_sizes)
        self.optimizer_states = {}

    def build_model(self, args):
        return inject_sam_adapter(super().build_model(args), args.adapter_mlp_ratio, args.adapter_scale)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        return torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad],
                                lr=self.args.lr, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        if getattr(self.args, 'recipe', 'legacy') == 'unified':
            return self.segmentation_loss(outputs, labels)
        return F.binary_cross_entropy_with_logits(
            outputs, labels, pos_weight=outputs.new_tensor(self.args.adapter_pos_weight))

    def client_train(self, client_id, loader, round_idx):
        if self.persist_optimizer:
            return super().client_train(client_id, loader, round_idx)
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
        self.optimizer_states[client_id] = _cpu_snapshot(optimizer.state_dict())
        del optimizer
        self.collect_update(client_id, self._trainable_state())
        return total_loss / max(steps, 1)

    def state_dict(self):
        return {**super().state_dict(), 'optimizer_states': self.optimizer_states}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.optimizer_states = _cpu_snapshot(state['optimizer_states'])
