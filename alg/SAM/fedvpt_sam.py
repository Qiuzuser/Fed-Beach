"""FedVPT-SAM†：FedAvg + 视觉 prompt 微调（VPT, Jia et al., ECCV 2022）迁移到零提示 SAM。

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

unified：Normal(0,.02)提示、dropout=0、持久客户端AdamW，余弦1e-4→1e-6；下述配方供legacy溯源。

- 微调部位按 PTSAM：冻结 SAM 的三个组件，图像编码器 12 层各有一组 prompt（同层各窗口共享），
  掩码解码器输入 token 序列末尾接一组 prompt（见 network/SAM/sam_vpt.py），另有两类输出头。
- 本地优化按 VPT 官方仓库 KMnP/vpt（commit 4410440）：
  - SGD，momentum=0.9；lr=0.01（src/configs/config.py 的 SOLVER.BASE_LR），weight_decay=1e-4
    （configs/base-prompt.yaml）；train.py 直接使用 BASE_LR，不按 batch 缩放；
  - 分类头最后一层的 bias 不做 weight decay（src/solver/optimizer.py），这里对应输出头的 bias；
  - 学习率按 epoch 更新：前 10 个 epoch 从 0 线性升到 1 倍，之后余弦降到 0（src/solver/lr_scheduler.py
    的 WarmupCosineSchedule，第 0 个 epoch 倍率为 0），不裁剪梯度；
  - VPT-deep 的 prompt dropout 0.1（论文附录 A.1、demo.ipynb 的正式运行命令）。
- 编码器每层、解码器各 8 个 prompt：Prompt 范式各方法统一的 prompt 数（用户定），取自 PTSAM 在 SAM 上的设置。
  VPT 按数据集在验证集上选这个数，仓库默认值 5 只是兜底。
  官方训练 100 个 epoch；这里每轮本地训练 1 个 epoch，余弦的终点取本 benchmark 的最大轮数（--iters），
  warmup 仍为 10 个 epoch，即前 10 轮。
- 联邦部分按 FedAvg（McMahan et al.）和 shaoxiongji/federated-learning：每个客户端每轮从下发的全局参数开始
  并新建优化器；编码器各层 prompt、解码器 prompt 和输出头分别按可见客户端训练样本数加权平均后广播，P=G。
"""
import math

import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_vpt import inject_sam_vpt
from util.sam.protocol import is_unified


def warmup_cosine(epoch, warmup_epochs, total_epochs):
    """VPT WarmupCosineSchedule 的学习率倍率（cycles=0.5）：第 epoch 个 epoch（从 0 开始）使用的倍率。"""
    if epoch < warmup_epochs:
        return epoch / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


class FedVPTSAM(FedAvgSAM):
    default_hparams = {'lr': 0.01, 'weight_decay': 1e-4, 'prompt_tokens': 8, 'decoder_prompt_tokens': 8,
                       'prompt_dropout': 0.1, 'warmup_rounds': 10}
    fingerprint_keys = ('prompt_tokens', 'decoder_prompt_tokens', 'prompt_dropout', 'warmup_rounds')
    has_private_params = False
    uses_persistent_optimizer = True

    def build_model(self, args):
        return inject_sam_vpt(super().build_model(args), args.prompt_tokens, args.decoder_prompt_tokens,
                              args.prompt_dropout, paired_init=is_unified(args))

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                (no_decay if name == 'head.bias' else decay).append(param)
        return torch.optim.SGD([{'params': decay, 'weight_decay': self.args.weight_decay},
                                {'params': no_decay, 'weight_decay': 0.0}],
                               lr=self.args.lr, momentum=0.9)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        if self.persist_optimizer:
            return
        # 一轮即一个本地 epoch，轮内学习率不变
        scale = warmup_cosine(round_idx, self.args.warmup_rounds, self.args.iters)
        for group in optimizer.param_groups:
            group['lr'] = self.args.lr * scale
