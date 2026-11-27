"""FedAvg–AdapterSAM† 的二维瓶颈 Adapter。

编码器位置按 Med-SA / FedFMS：注意力输出上的残差 Adapter，以及与 MLP
并行、乘 scale 的非残差 Adapter。保留当前 SAM 的归一化、窗口和位置编码路径。
解码器按 Med-SA Fig. 1(d) 的三个位置：token→image 残差之后、与 token MLP
并行、image→token 残差之后。零提示协议下用普通 Adapter 替代 HyP-Adpt。
原始 SAM 参数全部冻结，只有新 Adapter 和任务头参与训练；Nuclei为4→1单通道头。
"""
import math

import torch.nn as nn

from network.SAM.segment_anything.modeling.image_encoder import window_partition, window_unpartition


class BottleneckAdapter(nn.Module):
    """沿用 FedFMS common.Adapter：Linear → GELU → Linear，默认宽度为 d/4。

权重、bias 使用 nn.Linear 默认初始化；上投影不额外置零。
"""

    def __init__(self, dim, mlp_ratio=0.25, skip_connect=True):
        super().__init__()
        if not math.isfinite(mlp_ratio) or not 0 < mlp_ratio <= 1:
            raise ValueError('adapter_mlp_ratio must be in (0, 1]')
        hidden = int(dim * mlp_ratio)
        if hidden < 1:
            raise ValueError(f'adapter_mlp_ratio={mlp_ratio} gives zero hidden units for dim={dim}')
        self.skip_connect = skip_connect
        self.act = nn.GELU()
        self.D_fc1 = nn.Linear(dim, hidden)
        self.D_fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        delta = self.D_fc2(self.act(self.D_fc1(x)))
        return x + delta if self.skip_connect else delta


class AdapterEncoderBlock(nn.Module):
    def __init__(self, block, mlp_ratio=0.25, scale=0.5):
        super().__init__()
        self.block = block.requires_grad_(False)
        dim = block.norm1.normalized_shape[0]
        self.attn_adapter = BottleneckAdapter(dim, mlp_ratio)
        self.mlp_adapter = BottleneckAdapter(dim, mlp_ratio, skip_connect=False)
        self.scale = scale

    def forward(self, x):
        block = self.block
        shortcut = x
        x = block.norm1(x)
        if block.window_size > 0:
            height, width = x.shape[1:3]
            x, pad_hw = window_partition(x, block.window_size)
        x = self.attn_adapter(block.attn(x))
        if block.window_size > 0:
            x = window_unpartition(x, block.window_size, pad_hw, (height, width))
        x = shortcut + x
        normalized = block.norm2(x)
        return x + block.mlp(normalized) + self.scale * self.mlp_adapter(normalized)


class AdapterTwoWayAttentionBlock(nn.Module):
    """只在每个 TwoWayAttentionBlock 注入三个 Adapter，块外最终注意力保持原样。"""

    def __init__(self, block, mlp_ratio=0.25, scale=0.5):
        super().__init__()
        self.block = block.requires_grad_(False)
        dim = block.norm1.normalized_shape[0]
        self.token_adapter = BottleneckAdapter(dim, mlp_ratio)
        self.mlp_adapter = BottleneckAdapter(dim, mlp_ratio, skip_connect=False)
        self.image_adapter = BottleneckAdapter(dim, mlp_ratio)
        self.scale = scale

    def forward(self, queries, keys, query_pe, key_pe):
        block = self.block
        # SAM 第一块的 self-attention 不加外侧残差，也不加 query_pe。
        if block.skip_first_layer_pe:
            queries = block.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            queries = queries + block.self_attn(q=q, k=q, v=queries)
        queries = block.norm1(queries)

        q, k = queries + query_pe, keys + key_pe
        queries = self.token_adapter(queries + block.cross_attn_token_to_image(q=q, k=k, v=keys))
        queries = block.norm2(queries)

        queries = queries + block.mlp(queries) + self.scale * self.mlp_adapter(queries)
        queries = block.norm3(queries)

        q, k = queries + query_pe, keys + key_pe
        keys = self.image_adapter(keys + block.cross_attn_image_to_token(q=k, k=q, v=queries))
        keys = block.norm4(keys)
        return queries, keys


def inject_sam_adapter(model, mlp_ratio=0.25, scale=0.5):
    if not math.isfinite(scale) or scale < 0:
        raise ValueError('adapter_scale must be finite and non-negative')
    for component in (model.image_encoder, model.prompt_encoder, model.mask_decoder):
        component.requires_grad_(False)
    model.image_encoder.blocks = nn.ModuleList(
        AdapterEncoderBlock(block, mlp_ratio, scale) for block in model.image_encoder.blocks)
    transformer = model.mask_decoder.transformer
    transformer.layers = nn.ModuleList(
        AdapterTwoWayAttentionBlock(block, mlp_ratio, scale) for block in transformer.layers)
    if getattr(model, 'output_mode', 'legacy_head') == 'legacy_head':
        model.head.requires_grad_(True)
    return model
