"""SAM 的 LoRA 注入，供 SAM 上基于 LoRA 的方法共用。

实现按 microsoft/LoRA（loralib，commit c4593f0）：A 用 kaiming_uniform_(a=√5) 初始化，B 置零，
增量乘 α/r，dropout 只作用在 LoRA 支路的输入上。初始时 BA=0，模型输出与原 SAM 完全相同。

插入位置按 CellSeg1（Zhou et al., 2024）：
- 图像编码器：每个 block 的融合 qkv 线性层只给 q、v 两部分各加一组秩 r 的 LoRA，k 部分不变，
  等价于 loralib 的 ``MergedLinear(enable_lora=[True, False, True])``。
- 掩码解码器：两个 TwoWayAttentionBlock 中的 token 自注意力、token→图像、图像→token 交叉注意力，
  以及最后一层 token→图像注意力，共 7 处注意力的 q_proj、v_proj 各加一组 LoRA。
SAM 原有的图像编码器、提示编码器、掩码解码器全部冻结。

与 loralib 的一处差别：不在 eval() 时把 BA 合并进冻结权重。联邦训练每轮都会替换 A、B，
合并、拆分会让冻结权重带上过期的增量并累积浮点误差；不合并时前向结果与 loralib 未合并时相同。
"""
import math

import torch
import torch.nn as nn

from network.common.lora import LoRALinear


class LoRAQVLinear(nn.Module):
    """融合 qkv 线性层，只在 q、v 两部分加秩 r 的 LoRA。

    默认 q、v 共用同一次 dropout，与 loralib 的 MergedLinear 一致；``independent_dropout=True`` 时
    q、v 各自采样，与 peft 把 q、v 当作两个独立线性层时一致。
    """

    def __init__(self, linear: nn.Linear, r: int, alpha: float, dropout: float = 0.0,
                 independent_dropout: bool = False):
        super().__init__()
        self.independent_dropout = independent_dropout
        if linear.out_features % 3 != 0:
            raise ValueError('fused qkv output size must be divisible by three')
        self.linear = linear
        for param in self.linear.parameters():
            param.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dim = linear.out_features // 3
        self.lora_A_q = nn.Parameter(torch.empty(r, linear.in_features))
        self.lora_B_q = nn.Parameter(torch.zeros(self.dim, r))
        self.lora_A_v = nn.Parameter(torch.empty(r, linear.in_features))
        self.lora_B_v = nn.Parameter(torch.zeros(self.dim, r))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        out = self.linear(x)
        x_q = self.dropout(x)
        x_v = self.dropout(x) if self.independent_dropout else x_q
        dq = (x_q @ self.lora_A_q.t() @ self.lora_B_q.t()) * self.scale
        dv = (x_v @ self.lora_A_v.t() @ self.lora_B_v.t()) * self.scale
        d = self.dim
        return torch.cat((out[..., :d] + dq, out[..., d:2 * d], out[..., 2 * d:] + dv), dim=-1)


def decoder_attentions(mask_decoder):
    """掩码解码器里的 7 处注意力：每个 block 的自注意力与两个交叉注意力，加最后的 token→图像注意力。"""
    transformer = mask_decoder.transformer
    attentions = [attn for layer in transformer.layers
                  for attn in (layer.self_attn, layer.cross_attn_token_to_image, layer.cross_attn_image_to_token)]
    attentions.append(transformer.final_attn_token_to_image)
    return attentions


def inject_sam_lora(model, r, alpha, dropout=0.0, independent_dropout=False):
    """冻结 SAMSegmenter 中 SAM 的三个组件，再按 CellSeg1 的位置注入 LoRA；沿用模型输出模式，统一协议无任务头。

    ``independent_dropout`` 只影响编码器融合 qkv 中 q、v 的 dropout 是否分别采样；解码器的 q_proj、v_proj
    本来就是两个独立线性层。
    """
    for component in (model.image_encoder, model.prompt_encoder, model.mask_decoder):
        for param in component.parameters():
            param.requires_grad_(False)
    for block in model.image_encoder.blocks:
        block.attn.qkv = LoRAQVLinear(block.attn.qkv, r, alpha, dropout, independent_dropout)
    for attn in decoder_attentions(model.mask_decoder):
        attn.q_proj = LoRALinear(attn.q_proj, r, alpha, dropout)
        attn.v_proj = LoRALinear(attn.v_proj, r, alpha, dropout)
    return model
