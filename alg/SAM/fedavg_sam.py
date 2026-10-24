"""FedAvg 全参数微调 SAM。

Nuclei默认unified协议使用公共BCE(pos_weight=2)。以下损失配方描述保留供legacy实验溯源。

- 微调部位按 MedSAM（Nat. Commun. 2024）：训练 image encoder 和 mask decoder（含两类输出头），
  冻结 prompt encoder；输入统一零提示，不参与损失的 IoU 预测头冻结（见 network/SAM/sam_seg.py）。
- 本地优化按 MedSAM 默认：AdamW lr=1e-4、weight_decay=0.01，无学习率调度；损失为 Dice + BCE。
  每个客户端每轮从下发的全局模型开始并重建优化器，客户端不跨轮保留状态（标准 FedAvg）。
- 聚合：全部可训练参数按可见客户端训练样本数加权平均（FedAvg 论文的 n_k/n）；参考代码
  shaoxiongji/federated-learning 为等权平均，这里取论文口径。广播后各客户端与全局模型相同，
  没有私有参数，P=G。
- 服务器端的全局参数和聚合累加量都放在 CPU，不计入客户端显存。
"""
import torch

from network.SAM import sam_seg
from util.sam.metrics import segmentation_loss, weighted_bce_loss
from util.sam.protocol import is_unified, cpu_snapshot


class FedAvgSAM:
    default_hparams = {'lr': 1e-4, 'weight_decay': 0.01}
    has_private_params = False
    uses_persistent_optimizer = False

    def __init__(self, args, train_sizes):
        """train_sizes: {可见客户端编号: 训练图像数}，决定聚合权重。"""
        self.args = args
        self.device = torch.device(args.device)
        self.model = self.build_model(args).to(device=self.device, dtype=torch.float32)
        self.persist_optimizer = is_unified(args) and self.uses_persistent_optimizer
        if self.persist_optimizer:
            self.optimizer_states = {}
            self.optimizer_param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        total = sum(train_sizes.values())
        self.client_weights = {c: n / total for c, n in train_sizes.items()}
        self.global_state = self._trainable_state()
        self._aggregate = None

    def build_model(self, args):
        return sam_seg.build_sam_segmenter(args)

    def make_optimizer(self):
        return torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.args.lr, weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        """本地训练的目标函数：Dice + BCE 分割损失。带正则的方法（如 PEGO）在此加上正则项。"""
        return self.segmentation_loss(outputs, labels)

    def segmentation_loss(self, outputs, labels):
        if is_unified(self.args):
            return weighted_bce_loss(outputs, labels, getattr(self.args, 'seg_pos_weight', 2.))
        return segmentation_loss(outputs, labels)

    def unified_adam_optimizer(self):
        return torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad],
                                lr=self.args.lr, betas=(.9, .999), eps=1e-8,
                                weight_decay=self.args.weight_decay)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        """每个本地步在 backward 之后、optimizer.step() 之前调用；全参数 FedAvg 学习率恒定、不裁剪梯度。"""

    def _trainable_state(self):
        return {name: p.detach().cpu().clone()
                for name, p in self.model.named_parameters() if p.requires_grad}

    def _load(self, state):
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in state.items():
                params[name].copy_(value)

    def load_client(self, client_id):
        """本地训练开始前把模型设为该客户端收到的参数；FedAvg 中即下发的全局参数。"""
        self._load(self.global_state)

    def collect_update(self, client_id, update):
        """收下客户端训练后的可训练参数；FedAvg 把全部参数按样本数加权累加，等 server_aggre 汇总。"""
        self._add_weighted(update, self.client_weights[client_id])

    def _add_weighted(self, update, weight):
        if self._aggregate is None:
            self._aggregate = {name: weight * value for name, value in update.items()}
        else:
            for name, value in update.items():
                self._aggregate[name].add_(value, alpha=weight)

    def client_train(self, client_id, loader, round_idx):
        """一个客户端一轮本地训练（1 个 epoch），返回平均训练损失。"""
        self.load_client(client_id)
        optimizer = self.make_optimizer()
        if self.persist_optimizer and client_id in self.optimizer_states:
            optimizer.load_state_dict(self.optimizer_states[client_id])
        self.model.train()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            total_loss += self.train_step(images, labels, optimizer, round_idx, steps, len(loader))
            steps += 1
        # 释放梯度和优化器状态，下一个客户端的显存统计从干净状态开始
        self.model.zero_grad(set_to_none=True)
        if self.persist_optimizer:
            self.optimizer_states[client_id] = cpu_snapshot(optimizer.state_dict())
        del optimizer
        self.collect_update(client_id, self._trainable_state())
        return total_loss / max(steps, 1)

    def train_step(self, images, labels, optimizer, round_idx, step, steps_per_round):
        """一个本地步：前向、反向、更新，返回本步损失。需要多路前向的方法（如 FedPGP）覆盖这里。"""
        loss = self.training_loss(self.model(images), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.before_step(optimizer, round_idx, step, steps_per_round)
        optimizer.step()
        return loss.item()

    def server_aggre(self):
        if self._aggregate is None:
            raise RuntimeError('server_aggre called before any client update')
        self.global_state, self._aggregate = self._aggregate, None
        self._load(self.global_state)

    def communication_payloads(self):
        """{客户端: (上传字节, 下载字节)}：每个可见客户端上传本地可训练参数、下载聚合结果，均为 FP32。"""
        nbytes = sum(v.numel() * v.element_size() for v in self.global_state.values())
        return {c: (nbytes, nbytes) for c in self.client_weights}

    def global_model(self):
        self._load(self.global_state)
        return self.model

    def personal_model(self, client_id):
        # 广播后客户端模型即全局模型
        return self.global_model()

    def state_dict(self):
        state = {'global_state': self.global_state}
        if self.persist_optimizer:
            state.update(optimizer_states=self.optimizer_states,
                         optimizer_param_names=self.optimizer_param_names)
        return state

    def load_state_dict(self, state):
        if self.persist_optimizer:
            if state.get('optimizer_param_names') != self.optimizer_param_names:
                raise ValueError('Missing or incompatible persistent optimizer parameter mapping')
            if not set(state['optimizer_states']).issubset(self.client_weights):
                raise ValueError('Optimizer state belongs to different clients')
            self.optimizer_states = cpu_snapshot(state['optimizer_states'])
        self.global_state = state['global_state']
        self._load(self.global_state)
