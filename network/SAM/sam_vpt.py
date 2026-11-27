"""SAM 的视觉 prompt 注入，供 FedVPT-SAM† 使用。

统一框架使用paired_init=True：所有直接提示Normal(0,.02)，与FedPGP sigma逐层配对。
以下Xavier描述仅用于legacy初始化。

位置按 PTSAM（Piater et al., CVPRW 2025）：冻结 SAM 的三个组件，在两处加可学习 prompt。
- 图像编码器：VPT-deep。12 个 block 各有自己的一组 prompt，在该层输入端加入图像 token 序列；
  同一层的各个窗口共享这组 prompt，4 个全局注意力层每张图接一份。
- 掩码解码器：一组 prompt 接在解码器输入 token 序列的末尾，即零提示时为空的稀疏提示位置：
  tokens = [IoU token, 4 个 mask token, prompt]。原有输出 token 和 no-prompt embedding（稠密提示）保持不变。

编码器 prompt 的做法按 VPT 官方仓库 KMnP/vpt（commit 4410440）：
- ``src/models/vit_prompt/vit.py``：每层一组 prompt，下一层换成新的一组（deep），Xavier 均匀初始化，
  范围 ±sqrt(6/(3·16·16 + d))，插入前加 prompt dropout；
- ``src/models/vit_prompt/swin_transformer.py``：窗口注意力中同一组 prompt 复制到每个窗口，
  相对位置偏置在涉及 prompt 的位置补 0。
prompt 与图像 token 一起经过本层的 norm1 和冻结的 qkv。由于本层输出的 prompt 会被下一层的新 prompt 替换、
最后一层之后也被丢弃，这里只计算 prompt 的 key、value，不计算它们的 query、残差和 MLP，结果与 VPT-deep 相同。

解码器 prompt 是 PTSAM 的设计，VPT 中没有；初始化沿用同一个 Xavier 公式（d=256），不加 dropout。
"""
import math

import torch
import torch.nn as nn

from network.SAM.segment_anything.modeling.image_encoder import (
    add_decomposed_rel_pos, window_partition, window_unpartition)

PATCH_FAN_IN = 3 * 16 * 16  # SAM ViT-B 的 patch embedding 输入维度，VPT 的初始化公式用它


def paired_normal_initialization(shared, private, rng_state):
    """Match VPT and PGP sigma before drawing any private factors.

    A local CPU generator starts at the pre-injection RNG state. Draw shared
    prompts in encoder-layer/decoder order, then private factors. This keeps
    matching prompts identical without correlating U/V with those same draws.
    """
    generator = torch.Generator(device='cpu').set_state(rng_state)
    for parameter in (*shared, *private):
        nn.init.normal_(parameter, mean=0., std=.02, generator=generator)


def xavier_bound(dim):
    """VPT 的 prompt 初始化范围：sqrt(6 / (3·patch面积 + prompt 维度))。"""
    return math.sqrt(6.0 / (PATCH_FAN_IN + dim))


def prompted_attention(attn, x, prompt):
    """SAM Attention 的前向，key/value 另加一组 prompt。

    x: (B, H, W, C)，B 在窗口注意力中为 batch×窗口数；prompt 已经过 norm1，可以是
    - (n, C)：x 中所有窗口和图像共享同一组；
    - (G, n, C)：每张图一组（TRIP 按图混合专家），第 g 组用于 x 中第 g 段连续的 B/G 个窗口，
      即 window_partition 后第 g 张图的全部窗口。
    图像 token 之间照常加分解的相对位置偏置，涉及 prompt 的位置偏置为 0；只返回图像 token 的输出。
    """
    B, H, W, _ = x.shape
    heads = attn.num_heads
    qkv = attn.qkv(x).reshape(B, H * W, 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, B * heads, H * W, -1).unbind(0)
    if prompt.dim() == 2:
        prompt = prompt.unsqueeze(0)
    groups, n = prompt.shape[:2]
    if B % groups:
        raise ValueError(f'{groups} prompt groups cannot be spread over {B} windows')
    _, k_p, v_p = attn.qkv(prompt).reshape(groups, n, 3, heads, -1).permute(2, 0, 3, 1, 4).unbind(0)  # (G, heads, n, hd)
    k_p = k_p.repeat_interleave(B // groups, dim=0).reshape(B * heads, n, -1)
    v_p = v_p.repeat_interleave(B // groups, dim=0).reshape(B * heads, n, -1)

    scores = (q * attn.scale) @ k.transpose(-2, -1)
    if attn.use_rel_pos:
        scores = add_decomposed_rel_pos(scores, q, attn.rel_pos_h, attn.rel_pos_w, (H, W), (H, W))
    weights = torch.cat((scores, (q * attn.scale) @ k_p.transpose(-2, -1)), dim=-1).softmax(dim=-1)
    out = weights[..., :H * W] @ v + weights[..., H * W:] @ v_p
    out = out.view(B, heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return attn.proj(out)


class PromptedBlock(nn.Module):
    """SAM 图像编码器的一个 block，加上本层自己的一组 prompt（VPT-deep）。原 block 的参数全部冻结。"""

    def __init__(self, block, num_tokens, dropout=0.0):
        super().__init__()
        self.block = block.requires_grad_(False)
        dim = block.norm1.normalized_shape[0]
        self.prompt = nn.Parameter(torch.empty(num_tokens, dim))
        nn.init.uniform_(self.prompt, -xavier_bound(dim), xavier_bound(dim))
        self.prompt_dropout = nn.Dropout(dropout)

    def forward(self, x):
        return prompted_block_forward(self.block, x, self.prompt_dropout(self.prompt))


def prompted_block_forward(blk, x, prompt):
    """SAM 编码器 block 的前向，prompt 在本层输入端与图像 token 一起经过 norm1，只作为 key/value 参与注意力。

    prompt 为 (n, C) 时所有图像共享；为 (B, n, C) 时每张图一组，同一张图的各窗口共享本图这一组。
    """
    shortcut = x
    x = blk.norm1(x)
    prompt = blk.norm1(prompt)
    if blk.window_size > 0:
        H, W = x.shape[1], x.shape[2]
        x, pad_hw = window_partition(x, blk.window_size)
    x = prompted_attention(blk.attn, x, prompt)
    if blk.window_size > 0:
        x = window_unpartition(x, blk.window_size, pad_hw, (H, W))
    x = shortcut + x
    return x + blk.mlp(blk.norm2(x))


class PromptedMaskDecoder(nn.Module):
    """在掩码解码器输入 token 序列的末尾接一组可学习 prompt；原解码器冻结。"""

    def __init__(self, mask_decoder, num_tokens):
        super().__init__()
        self.decoder = mask_decoder.requires_grad_(False)
        dim = mask_decoder.transformer_dim
        self.prompt = nn.Parameter(torch.empty(num_tokens, dim))
        nn.init.uniform_(self.prompt, -xavier_bound(dim), xavier_bound(dim))

    def predict_masks(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings):
        prompt = self.prompt.unsqueeze(0).expand(sparse_prompt_embeddings.shape[0], -1, -1)
        return self.decoder.predict_masks(
            image_embeddings=image_embeddings, image_pe=image_pe,
            sparse_prompt_embeddings=torch.cat((sparse_prompt_embeddings, prompt), dim=1),
            dense_prompt_embeddings=dense_prompt_embeddings)


def inject_sam_vpt(model, num_tokens, decoder_tokens, dropout=0.0, paired_init=False):
    """冻结 SAMSegmenter 中 SAM 的三个组件，加编码器各层 prompt 和解码器 prompt；沿用模型输出模式，统一协议无任务头。"""
    rng_state = torch.get_rng_state() if paired_init else None
    for component in (model.image_encoder, model.prompt_encoder, model.mask_decoder):
        component.requires_grad_(False)
    model.image_encoder.blocks = nn.ModuleList(
        PromptedBlock(block, num_tokens, dropout) for block in model.image_encoder.blocks)
    model.mask_decoder = PromptedMaskDecoder(model.mask_decoder, decoder_tokens)
    if paired_init:
        shared = [block.prompt for block in model.image_encoder.blocks] + [model.mask_decoder.prompt]
        paired_normal_initialization(shared, [], rng_state)
    return model
