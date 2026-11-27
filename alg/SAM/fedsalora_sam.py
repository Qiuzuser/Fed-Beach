"""FedSA-LoRA-SAM: shared A, private B, native mask0 output.

Unified v4 uses BCE + soft Dice and persistent per-client AdamW (cosine lr=1e-4 to 1e-6, wd=.1).
P uses shared A and the client's B after broadcast. G/U temporarily use the
unweighted mean of visible clients' B; there is no task head or head search.
The explicit legacy recipe retains its historical private output head and SGD.
"""
import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_lora import inject_sam_lora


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
        # 各客户端的私有 B 均从全零开始；显式 legacy 模式另复制旧任务头。
        self.private_states = {c: {k: v.clone() for k, v in initial.items() if is_private(k)}
                               for c in self.client_weights}

    def build_model(self, args):
        return inject_sam_lora(super().build_model(args), args.lora_r, args.lora_alpha, args.lora_dropout,
                               independent_dropout=True)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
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
        """Upload private B and download its temporary mean for G evaluation.

        The historical recipe counts uploads only, including its legacy head.
        No evaluation download overwrites a client's stored private factors.
        """
        sizes = {c: {n: v.numel() * v.element_size() for n, v in state.items()}
                 for c, state in self.private_states.items()}
        return {c: (sum(values.values()), sum(values.values()) if self.persist_optimizer else 0)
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
            raise ValueError('FedSA evaluation requires exactly the visible clients')
        return {'head_policy': 'none_mask0', 'private_B': 'temporary_equal_mean'}

    def global_model(self):
        self._load(self.global_state)
        if self.persist_optimizer:
            self._load(self._mean_B())
        else:
            self._load(self._private_mean())
        return self.model

    def personal_model(self, client_id):
        self.load_client(client_id)
        return self.model

    def state_dict(self):
        state = {**super().state_dict(), 'private_states': self.private_states}
        return state

    def load_state_dict(self, state):
        if set(state['private_states']) != set(self.private_states) or any(
                set(values) != set(self.private_states[c]) for c, values in state['private_states'].items()):
            raise ValueError('FedSA private parameter layout or visible clients changed')
        super().load_state_dict(state)
        self.private_states = state['private_states']
