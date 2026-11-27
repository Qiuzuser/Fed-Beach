"""FedAvg 全参数微调 SAM。

当前unified v4：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；
每客户端独立保留优化器矩与step，跨轮连续，不参与聚合。以下优化描述仅供legacy溯源。

Nuclei默认unified协议使用普通BCE + soft Dice。以下损失配方描述保留供legacy实验溯源。

- 微调部位按 MedSAM（Nat. Commun. 2024）：训练 image encoder 和 mask decoder（含两类输出头），
  冻结 prompt encoder；输入统一零提示，不参与损失的 IoU 预测头冻结（见 network/SAM/sam_seg.py）。
- 本地优化按 MedSAM 默认：AdamW lr=1e-4、weight_decay=0.01，无学习率调度；损失为 Dice + BCE。
  legacy实现每个客户端每轮重建优化器，不跨轮保留状态。
- 聚合：全部可训练参数按可见客户端训练样本数加权平均（FedAvg 论文的 n_k/n）；参考代码
  shaoxiongji/federated-learning 为等权平均，这里取论文口径。广播后各客户端与全局模型相同，
  没有私有参数，P=G。
- 服务器端的全局参数和聚合累加量都放在 CPU，不计入客户端显存。
"""
import torch

from network.SAM import sam_seg
from util.sam.metrics import segmentation_loss, segmentation_loss_contract
from util.sam.protocol import (is_unified, cpu_snapshot, recipe_version,
                               prompt_uses_constant_adam, optimizer_schedule_contract)
from util.sam.scheduling import ClientCosineSchedule, cosine_lr, validate_schedule_state


class FedAvgSAM:
    default_hparams = {'lr': 1e-4, 'weight_decay': 0.01}
    has_private_params = False
    uses_persistent_optimizer = True
    schedule_branches = ('shared',)

    def __init__(self, args, train_sizes):
        """train_sizes: {可见客户端编号: 训练图像数}，决定聚合权重。"""
        loss_ablation = getattr(args, 'loss_ablation', None)
        if loss_ablation and (loss_ablation != 'bce_pos2' or not is_unified(args)
                              or args.alg not in ('fedavglora_sam', 'fedpego_sam')):
            raise ValueError('BCE(pos_weight=2) ablation supports unified FedAvg-LoRA/PEGO only')
        if is_unified(args):
            expected_weight = 2. if loss_ablation == 'bce_pos2' else 1.
            if (getattr(args, 'seg_pos_weight', None) not in (None, expected_weight)
                    or any(getattr(args, key, None) not in (None, 1.)
                           for key in ('adapter_pos_weight', 'lateft_pos_weight'))):
                raise ValueError('Unified SAM requires unweighted BCE + soft Dice unless the '
                                 'BCE(pos_weight=2) loss ablation is explicitly selected')
        self.args = args
        self.device = torch.device(args.device)
        self.model = self.build_model(args).to(device=self.device, dtype=torch.float32)
        self.persist_optimizer = is_unified(args) and self.uses_persistent_optimizer
        self.use_cosine_schedule = not prompt_uses_constant_adam(args)
        if self.persist_optimizer:
            self.optimizer_states = {}
            self.lr_scheduler_states = {}
            self.optimizer_param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        total = sum(train_sizes.values())
        self.client_weights = {c: n / total for c, n in train_sizes.items()}
        self.global_state = self._trainable_state()
        self._aggregate = None

    def build_model(self, args):
        return sam_seg.build_sam_segmenter(args)

    def make_optimizer(self):
        if is_unified(self.args):
            return self.unified_adamw_optimizer()
        return torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.args.lr, weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        """本地训练的目标函数：Dice + BCE 分割损失。带正则的方法（如 PEGO）在此加上正则项。"""
        return self.segmentation_loss(outputs, labels)

    def segmentation_loss(self, outputs, labels):
        return segmentation_loss(outputs, labels, getattr(self.args, 'loss_ablation', None))

    def unified_adamw_optimizer(self):
        # Keep this entry point for existing method subclasses; Prompt can
        # explicitly request the user's constant-Adam experiment profile.
        optimizer = torch.optim.AdamW if self.use_cosine_schedule else torch.optim.Adam
        return optimizer([p for p in self.model.parameters() if p.requires_grad],
                                lr=self.args.lr, betas=(.9, .999), eps=1e-8,
                                weight_decay=self.args.weight_decay)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        """Legacy step hook; the unified client loop advances its cosine clock."""

    def _start_lr_schedule(self, client_id, loader, optimizer, branch='shared'):
        if not self.persist_optimizer or not self.use_cosine_schedule:
            return None
        if client_id not in self.client_weights or branch not in self.schedule_branches:
            raise ValueError('Unknown SAM cosine schedule client or branch')
        state = self.lr_scheduler_states.get(client_id, {}).get(branch)
        return ClientCosineSchedule(optimizer, len(loader), self.args.lr, state)

    def _finish_lr_schedule(self, client_id, schedule, branch='shared'):
        if schedule is not None:
            self.lr_scheduler_states.setdefault(client_id, {})[branch] = schedule.state_dict()

    def learning_rate_state(self):
        """Per-client/branch rates and actual update counters for round logs."""
        result = {}
        if self.persist_optimizer and not self.use_cosine_schedule:
            for client in self.optimizer_states:
                result[client] = {}
                for branch in self.schedule_branches:
                    states = (self.personal_optimizer_states if branch == 'personal' else self.optimizer_states)
                    if client not in states:
                        continue
                    completed = max((int(s['step']) for s in states[client]['state'].values()), default=0)
                    result[client][branch] = {'schedule': 'none', 'completed_steps': completed,
                        'initial_lr': self.args.lr, 'lr_start': self.args.lr,
                        'lr_last': self.args.lr, 'next_lr': self.args.lr}
            return result
        for client, branches in getattr(self, 'lr_scheduler_states', {}).items():
            result[client] = {}
            for branch, state in branches.items():
                t, total = state['completed_steps'], state['total_steps']
                result[client][branch] = {
                    **state,
                    'lr_start': cosine_lr(max(0, t-state['steps_per_epoch']), total, self.args.lr),
                    'lr_last': cosine_lr(max(0, t-1), total, self.args.lr),
                    'next_lr': cosine_lr(t, total, self.args.lr)}
        return result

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
        schedule = self._start_lr_schedule(client_id, loader, optimizer)
        self.model.train()
        total_loss, steps = 0.0, 0
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            total_loss += self.train_step(images, labels, optimizer, round_idx, steps, len(loader))
            if schedule is not None:
                schedule.step()
            steps += 1
        # 状态独立存至CPU后释放GPU对象；下轮恢复同一客户端的矩与step。
        self.model.zero_grad(set_to_none=True)
        if self.persist_optimizer:
            self.optimizer_states[client_id] = cpu_snapshot(optimizer.state_dict())
        self._finish_lr_schedule(client_id, schedule)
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
        if is_unified(self.args):
            state['training_contract'] = self._training_contract()
        if self.persist_optimizer:
            state.update(optimizer_states=self.optimizer_states,
                         optimizer_param_names=self.optimizer_param_names,
                         lr_scheduler_states=cpu_snapshot(self.lr_scheduler_states))
        return state

    def _training_contract(self):
        return {'version': recipe_version(self.args), 'output': 'mask0',
                'optimizer': 'AdamW' if self.use_cosine_schedule else 'Adam',
                'lr': self.args.lr, 'betas': [.9, .999], 'eps': 1e-8,
                'weight_decay': self.args.weight_decay,
                'loss': segmentation_loss_contract(getattr(self.args, 'loss_ablation', None)),
                'lr_schedule': optimizer_schedule_contract(self.args)}

    def load_state_dict(self, state):
        if is_unified(self.args) and state.get('training_contract') != self._training_contract():
            raise ValueError('SAM checkpoint uses an incompatible output/optimizer/loss protocol; restart from pretrained weights')
        if set(state['global_state']) != set(self.global_state):
            raise ValueError('SAM checkpoint trainable parameter layout mismatch')
        if self.persist_optimizer:
            if state.get('optimizer_param_names') != self.optimizer_param_names:
                raise ValueError('Missing or incompatible persistent optimizer parameter mapping')
            if not set(state['optimizer_states']).issubset(self.client_weights):
                raise ValueError('Optimizer state belongs to different clients')
            schedules = state.get('lr_scheduler_states')
            expected_schedules = set(state['optimizer_states']) if self.use_cosine_schedule else set()
            if not isinstance(schedules, dict) or set(schedules) != expected_schedules:
                raise ValueError('Missing or incompatible SAM client cosine scheduler states')
            if not self.use_cosine_schedule:
                for optimizer in state['optimizer_states'].values():
                    if any(group['lr'] != self.args.lr for group in optimizer['param_groups']):
                        raise ValueError('Constant-Adam checkpoint contains a changed learning rate')
            for client, branches in schedules.items():
                if set(branches) != set(self.schedule_branches):
                    raise ValueError('Missing or incompatible SAM cosine schedule branches')
                for branch, clock in branches.items():
                    expected_lr = validate_schedule_state(clock, self.args.lr)
                    optimizer_key = 'personal_optimizer_states' if branch == 'personal' else 'optimizer_states'
                    optimizer = state[optimizer_key][client]
                    if any(group['lr'] != expected_lr for group in optimizer['param_groups']):
                        raise ValueError('SAM optimizer learning rate disagrees with its cosine scheduler')
            self.optimizer_states = cpu_snapshot(state['optimizer_states'])
            self.lr_scheduler_states = cpu_snapshot(schedules)
        self.global_state = state['global_state']
        self._load(self.global_state)
