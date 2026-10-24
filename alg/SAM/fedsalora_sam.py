"""FedSA-LoRA-SAM†：选择性聚合 LoRA（Guo et al., ICLR 2025）迁移到零提示 SAM。

unified协议：共享A、私有B/H，持久客户端Adam；G/U仅临时平均B并按可见validation选H。
P_val选轮；下面的SGD、dropout和平均头描述仅对应legacy协议。

- 微调部位与 FedAvg+LoRA 相同（按 CellSeg1）：冻结 SAM 的三个组件，在图像编码器 qkv 的 q、v 两部分
  和掩码解码器 7 处注意力的 q_proj、v_proj 上加 LoRA，另有两类输出头。r=16 为用户指定。
- 按官方仓库 Pengxin-Guo/FedSA-LoRA（commit 5e616a0）的 glue/yamls/fedsa-lora.yaml：
  - ``personalization.local_param: ['lora_B', 'classifier']``：只有 A 上传、按训练样本数加权聚合并广播；
    B 和分类头留在各客户端。这里的分类头对应两类输出头；
  - LoRA 用 peft：α=16（论文代码 r=8，α 视为与 r 无关的常数，r=16 时仍取 16），dropout=0.05，
    q、v 是两个独立模块，dropout 分别采样；
  - FederatedScope 默认优化器 SGD，lr=0.02、momentum=0、weight_decay=0，无学习率调度，不裁剪梯度，
    每轮训练开始时新建优化器。
- 评估（本 benchmark 对原方法的改造）：
  - P 用各客户端自己的模型，即广播的 A 加本地的 B 和输出头；
  - 原方法没有全局模型，服务器上也没有 B。G、U 用构造的全局模型：聚合后的 A，加各可见客户端
    B 与输出头的算术平均（直接平均，不按样本数加权；与 CLIP/VLM 的 FedSA-LoRA 一致）；
  - 每次评估前各客户端上传一次 B 和输出头，计入通信量；服务器不把平均后的 B 下发覆盖客户端。
"""
import math
import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_lora import inject_sam_lora
from util.sam.metrics import evaluate


def is_private(name):
    """留在客户端的参数：LoRA 的 B 和两类输出头。"""
    return '.lora_B' in name or name.startswith('head.')


class FedSALoRASAM(FedAvgSAM):
    default_hparams = {'lr': 0.02, 'weight_decay': 0.0, 'lora_r': 16, 'lora_alpha': 16.0, 'lora_dropout': 0.05}
    fingerprint_keys = ('lora_r', 'lora_alpha', 'lora_dropout')
    has_private_params = True
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        super().__init__(args, train_sizes)
        initial = self.global_state
        self.global_state = {k: v for k, v in initial.items() if not is_private(k)}
        # 各客户端从同一份初始私有参数开始：B 全为 0，输出头为同一个随机初始化
        self.private_states = {c: {k: v.clone() for k, v in initial.items() if is_private(k)}
                               for c in self.client_weights}
        self.selected_global_head = None

    def build_model(self, args):
        return inject_sam_lora(super().build_model(args), args.lora_r, args.lora_alpha, args.lora_dropout,
                               independent_dropout=True)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adam_optimizer()
        return torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                               lr=self.args.lr, momentum=0.0, weight_decay=self.args.weight_decay)

    def load_client(self, client_id):
        self._load(self.global_state)
        self._load(self.private_states[client_id])

    def collect_update(self, client_id, update):
        self.private_states[client_id] = {k: v for k, v in update.items() if is_private(k)}
        self._add_weighted({k: v for k, v in update.items() if not is_private(k)},
                           self.client_weights[client_id])

    # 训练通信沿用 FedAvgSAM.communication_payloads：global_state 只含 A，所以每轮只上传、下载 A

    def evaluation_payloads(self):
        """Temporary B/H transfers for distributed G validation/test.

        Each client uploads its private B/H, receives mean B and the other
        candidate heads for validation selection. Its own head is already
        available. The selected head is reused for G; no private state changes.
        Historical centralized accounting remains isolated under legacy.
        """
        sizes = {c: {n: v.numel() * v.element_size() for n, v in state.items()}
                 for c, state in self.private_states.items()}
        heads = {c: sum(size for n, size in values.items() if n.startswith('head.'))
                 for c, values in sizes.items()}
        return {c: (sum(values.values()),
                    sum(size for n, size in values.items() if '.lora_B' in n)
                    + sum(heads.values()) - heads[c] if self.persist_optimizer else 0)
                for c, values in sizes.items()}

    def _private_mean(self):
        """各可见客户端私有参数（B 与输出头）的算术平均。"""
        states = list(self.private_states.values())
        return {name: torch.stack([state[name] for state in states]).mean(dim=0) for name in states[0]}

    def _mean_B(self):
        states = list(self.private_states.values())
        return {name: torch.stack([state[name] for state in states]).mean(0)
                for name in states[0] if '.lora_B' in name}

    def prepare_evaluation(self, val_loaders, device, class_names):
        if not self.persist_optimizer:
            return None  # Historical recipe keeps its original global-model definition.
        if set(val_loaders) != set(self.private_states):
            raise ValueError('G/U head selection requires exactly the visible validation clients')
        self._load(self.global_state)
        self._load(self._mean_B())
        scores = {}
        for candidate in sorted(self.private_states):
            self._load({n: t for n, t in self.private_states[candidate].items() if n.startswith('head.')})
            scores[candidate] = sum(evaluate(self.model, loader, device, class_names)['dice']
                                    for loader in val_loaders.values()) / len(val_loaders)
            if not math.isfinite(scores[candidate]):
                raise FloatingPointError('Non-finite validation score in G/U head selection')
        self.selected_global_head = max(sorted(scores), key=scores.get)
        return {'head_policy': 'val_select', 'selected_head_client': self.selected_global_head,
                'candidate_validation_scores': scores}

    def global_model(self):
        self._load(self.global_state)
        if self.persist_optimizer:
            if self.selected_global_head not in self.private_states:
                raise RuntimeError('Select the G/U head on visible validation before evaluation')
            self._load(self._mean_B())
            self._load({n: t for n, t in self.private_states[self.selected_global_head].items()
                        if n.startswith('head.')})
        else:
            self._load(self._private_mean())
        return self.model

    def personal_model(self, client_id):
        self.load_client(client_id)
        return self.model

    def state_dict(self):
        state = {**super().state_dict(), 'private_states': self.private_states}
        if self.persist_optimizer:
            state['selected_global_head'] = self.selected_global_head
        return state

    def load_state_dict(self, state):
        self.private_states = state['private_states']
        if self.persist_optimizer:
            self.selected_global_head = state['selected_global_head']
        super().load_state_dict(state)
