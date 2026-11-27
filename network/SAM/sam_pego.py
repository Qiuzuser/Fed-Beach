"""SAM 的 PEGO 注入，供 FedAvg + PEGO-SAM† 使用。

PEGO（Hu et al., ECCV 2024）在每个目标投影上放 N 个独立的秩 r LoRA（一个 LoRA 组），再加正交正则。
按官方仓库 JudgingH/PEGO（commit fb8700b）的 domainbed/networks/lora.py 与 algorithms.py：
- 每个 A 独立 kaiming_uniform_(a=√5) 初始化，B 置零；前向为 W x + Σ_g B_g A_g x，各组直接相加，
  不除以组数、不乘 α/r，没有 dropout。初始增量为 0，输出与原 SAM 相同。
- 每个投影的正则为 Preserve = Σ_g ||W (B_g A_g)^T||_1 和 Diversify = Σ_{g<h} ||(B_g A_g)(B_h A_h)^T||_1，
  ||·||_1 为逐元素绝对值之和。转置方向按官方可执行代码；论文 Eq.(4)(6) 写作 W^T(BA) 和 (B_iA_i)^T(B_jA_j)，
  两者一般不等价。与 network/common/pego.py（CLIP/VLM）的公式相同。

插入位置与 network/SAM/sam_lora.py 相同（按 CellSeg1）：冻结 SAM 的三个组件，在两处各放一组 LoRA：
- 图像编码器每个 block 的融合 qkv 中 q、v 两部分，k 不变，同官方的 _LoRA_qkv_timm；
- 掩码解码器 7 处注意力的 q_proj、v_proj。
官方只在 ViT 的 q、v 上加 LoRA 和正则；这里解码器的 14 个投影也计正则。

计算方式与官方的逐组循环在数学上相同，只是改成按组批量计算，减少小 kernel 的数量（SAM 每步有 38 个投影）：
- 前向 Σ_g B_g A_g x 写成一次拼接的乘法 [B_1 … B_N]([A_1; …; A_N] x)；
- 正则按结合律先乘小矩阵，W (B_g A_g)^T = (W A_g^T) B_g^T，(B_g A_g)(B_h A_h)^T = B_g (A_g A_h^T) B_h^T，
  同一投影的各组、各组对一次批量算完，最后仍对完整矩阵求逐元素 L1；
- 每个投影的正则在反向时重算，不保留 out×out 的中间矩阵。
每组的 A、B 仍是单独的参数（lora_A.g、lora_B.g），联邦聚合时逐个张量平均。
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from network.SAM.sam_lora import decoder_attentions


def _group_penalties(weight, a, b):
    """一个投影的 (Preserve, Diversify)。weight: (out, in)，a: (N, r, in)，b: (N, out, r)。"""
    preserve = torch.matmul(torch.matmul(weight, a.transpose(1, 2)), b.transpose(1, 2)).abs().sum()
    g, h = torch.triu_indices(len(a), len(a), offset=1, device=a.device)   # 每对 g<h 计一次
    gram = torch.matmul(a[g], a[h].transpose(1, 2))                          # A_g A_h^T
    diversify = torch.matmul(torch.matmul(b[g], gram), b[h].transpose(1, 2)).abs().sum()
    return preserve, diversify


class LoRAGroup(nn.Module):
    """N 个独立初始化的秩 r LoRA，增量直接相加，不缩放。"""

    def __init__(self, in_features, out_features, r, groups):
        super().__init__()
        if r <= 0 or groups <= 0:
            raise ValueError('PEGO rank and group count must be positive')
        self.lora_A = nn.ParameterList([nn.Parameter(torch.empty(r, in_features)) for _ in range(groups)])
        self.lora_B = nn.ParameterList([nn.Parameter(torch.zeros(out_features, r)) for _ in range(groups)])
        for a in self.lora_A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def forward(self, x):
        return (x @ torch.cat(tuple(self.lora_A)).t()) @ torch.cat(tuple(self.lora_B), dim=1).t()

    def penalties(self, weight):
        return checkpoint(_group_penalties, weight, torch.stack(tuple(self.lora_A)),
                          torch.stack(tuple(self.lora_B)), use_reentrant=False, preserve_rng_state=False)


class PEGOQVLinear(nn.Module):
    """融合 qkv 线性层，只在 q、v 两部分各加一组 LoRA，k 部分不变。"""

    def __init__(self, linear: nn.Linear, r: int, groups: int):
        super().__init__()
        if linear.out_features % 3 != 0:
            raise ValueError('fused qkv output size must be divisible by three')
        self.linear = linear.requires_grad_(False)
        self.dim = linear.out_features // 3
        self.adapter_q = LoRAGroup(linear.in_features, self.dim, r, groups)
        self.adapter_v = LoRAGroup(linear.in_features, self.dim, r, groups)

    def forward(self, x):
        out = self.linear(x)
        d = self.dim
        return torch.cat((out[..., :d] + self.adapter_q(x), out[..., d:2 * d],
                          out[..., 2 * d:] + self.adapter_v(x)), dim=-1)

    def projection_groups(self):
        """(冻结的 W_q 或 W_v, 对应的 LoRA 组)；W 取融合权重的前、后 dim 行，同官方的 w[:in]、w[-in:]。"""
        yield self.linear.weight[:self.dim], self.adapter_q
        yield self.linear.weight[2 * self.dim:], self.adapter_v


class PEGOProjection(nn.Module):
    """单个线性投影（解码器的 q_proj 或 v_proj）加一组 LoRA。"""

    def __init__(self, linear: nn.Linear, r: int, groups: int):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.adapter = LoRAGroup(linear.in_features, linear.out_features, r, groups)

    def forward(self, x):
        return self.linear(x) + self.adapter(x)

    def projection_groups(self):
        yield self.linear.weight, self.adapter


def inject_sam_pego(model, r, groups):
    """冻结 SAMSegmenter 中 SAM 的三个组件，在 CellSeg1 的位置放 PEGO LoRA 组；沿用模型输出模式，统一协议无任务头。"""
    for component in (model.image_encoder, model.prompt_encoder, model.mask_decoder):
        component.requires_grad_(False)
    for block in model.image_encoder.blocks:
        block.attn.qkv = PEGOQVLinear(block.attn.qkv, r, groups)
    for attn in decoder_attentions(model.mask_decoder):
        attn.q_proj = PEGOProjection(attn.q_proj, r, groups)
        attn.v_proj = PEGOProjection(attn.v_proj, r, groups)
    return model


def sam_pego_penalties(model):
    """全部 PEGO 投影的 Preserve、Diversify 之和。Diversify 只在同一投影的组之间两两计算，不跨投影。"""
    preserve, diversify = [], []
    for module in model.modules():
        if isinstance(module, (PEGOQVLinear, PEGOProjection)):
            for weight, group in module.projection_groups():
                p, d = group.penalties(weight)
                preserve.append(p)
                diversify.append(d)
    if not preserve:
        raise ValueError('model has no PEGO projections')
    return torch.stack(preserve).sum(), torch.stack(diversify).sum()
