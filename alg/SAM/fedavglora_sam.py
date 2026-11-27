"""FedAvg + LoRA 微调 SAM。

当前unified v4：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

unified协议：AdamW lr=1e-4、wd=.1，客户端状态跨轮保留，普通BCE + soft Dice，跨轮连续余弦调度、无裁剪。
以下来源配方仅对应legacy协议。

- 微调部位按 CellSeg1：冻结 SAM 的三个组件，只训练 LoRA（见 network/SAM/sam_lora.py）和两类输出头。
  LoRA 加在图像编码器 qkv 的 q、v 两部分，以及掩码解码器 7 处注意力的 q_proj、v_proj 上。r=16 为用户指定。
- LoRA 与本地优化按 microsoft/LoRA 官方仓库（commit c4593f0）的 RoBERTa-base GLUE 配置，
  即 examples/NLU/roberta_base_*.sh 加上其 HF Trainer 默认值：
  - α=16，增量按 α/r 缩放，LoRA 不加 dropout；
  - AdamW，betas=(0.9, 0.999)、eps=1e-8，lr=5e-4（README 结果表第一项 MNLI 的取值）；
  - weight_decay=0.1，bias 不衰减；
  - 6% 线性 warmup 后线性衰减到 0；
  - 梯度按全局范数裁剪到 1.0。
  官方配置是 r=8。LoRA 论文把 α 视为与 r 无关的常数（“set α to the first r we try and do not tune it”），
  所以 r 改为 16 时 α 仍取 16，缩放系数变为 1。
- 联邦部分按 FedAvg（McMahan et al.）和 shaoxiongji/federated-learning：
  - 每个客户端每轮从下发的全局 LoRA 开始，并新建优化器；
  - A、B 和输出头分别按可见客户端训练样本数加权平均后广播，没有私有参数，P=G。
- 学习率日程按客户端累计本地步数计算：总步数为 iters × 每轮本地步数，续训时直接由轮次算出位置。
"""
import math

import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_lora import inject_sam_lora


def linear_warmup_decay(step, total_steps, warmup_ratio):
    """HF get_linear_schedule_with_warmup 的学习率倍率：warmup 为 ceil(total×ratio) 步，第 0 步倍率为 0。"""
    warmup = math.ceil(total_steps * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup))


class FedAvgLoRASAM(FedAvgSAM):
    default_hparams = {'lr': 5e-4, 'weight_decay': 0.1, 'lora_r': 16, 'lora_alpha': 16.0,
                       'lora_dropout': 0.0, 'warmup_ratio': 0.06, 'max_grad_norm': 1.0}
    # lr、weight_decay 之外也进入续训指纹的方法超参数
    fingerprint_keys = ('lora_r', 'lora_alpha', 'lora_dropout', 'warmup_ratio', 'max_grad_norm')
    has_private_params = False
    uses_persistent_optimizer = True

    def build_model(self, args):
        return inject_sam_lora(super().build_model(args), args.lora_r, args.lora_alpha, args.lora_dropout)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                (no_decay if name.endswith('bias') else decay).append(param)
        return torch.optim.AdamW(
            [{'params': decay, 'weight_decay': self.args.weight_decay},
             {'params': no_decay, 'weight_decay': 0.0}],
            lr=self.args.lr, betas=(0.9, 0.999), eps=1e-8)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        if self.persist_optimizer:
            return
        scale = linear_warmup_decay(round_idx * steps_per_round + step,
                                    self.args.iters * steps_per_round, self.args.warmup_ratio)
        for group in optimizer.param_groups:
            group['lr'] = self.args.lr * scale
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], self.args.max_grad_norm)
