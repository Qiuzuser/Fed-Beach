"""SAM 的 FedPGP prompt 注入，供 FedPGP-SAM† 使用。

prompt 的位置与 FedVPT-SAM† 相同（按 PTSAM，见 network/SAM/sam_vpt.py）：
- 冻结 SAM 的三个组件；
- 图像编码器 12 层各有一组 prompt，在该层输入端加入图像 token 序列，同层各窗口共享；
- 掩码解码器输入 token 序列末尾接一组 prompt，保留输出 token 和 no-prompt embedding。

每组 prompt 按 FedPGP 官方仓库 TianyuCuiOvO/FedPGP（commit d43045b）trainers/fedpgp.py 的 PromptLearner
拆成共享部分 sigma 与私有低秩部分 U V：prompt = sigma + U @ V，三者都用 N(0, 0.02) 初始化。

前向有三种模式，对应官方的三路特征：
- ``personal``：sigma + U V，个性化分支，计算分割损失；
- ``global``：只用 sigma，全局分支；
- ``none``：不加任何 prompt，即冻结的零提示 SAM，作为对比损失的参考（官方用不带可学习 context 的冻结文本特征）。
解码器包装记下双向 Transformer 输出中 4 个 mask token 的嵌入，作为对比损失的表征。
"""
import torch
import torch.nn as nn

from network.SAM.sam_vpt import prompted_block_forward, paired_normal_initialization

PROMPT_MODES = ('personal', 'global', 'none')


class PGPPrompt(nn.Module):
    """一组 n×d 的 prompt：共享的 sigma 加私有低秩项 U(n×r) V(r×d)。"""

    def __init__(self, num_tokens, dim, rank):
        super().__init__()
        self.U = nn.Parameter(torch.empty(num_tokens, rank))
        self.V = nn.Parameter(torch.empty(rank, dim))
        self.sigma = nn.Parameter(torch.empty(num_tokens, dim))
        for param in (self.U, self.V, self.sigma):   # 与官方相同的初始化顺序
            nn.init.normal_(param, std=0.02)

    def forward(self, mode):
        return self.sigma if mode == 'global' else self.sigma + self.U @ self.V


class PGPBlock(nn.Module):
    """SAM 图像编码器的一个 block 加本层的 FedPGP prompt；``none`` 模式下就是原 block。"""

    def __init__(self, block, num_tokens, rank):
        super().__init__()
        self.block = block.requires_grad_(False)
        self.prompt = PGPPrompt(num_tokens, block.norm1.normalized_shape[0], rank)
        self.prompt_mode = 'personal'

    def forward(self, x):
        if self.prompt_mode == 'none':
            return self.block(x)
        return prompted_block_forward(self.block, x, self.prompt(self.prompt_mode))


class PGPMaskDecoder(nn.Module):
    """掩码解码器输入 token 序列末尾接 FedPGP prompt；记下最近一次前向中 mask token 的输出嵌入。"""

    def __init__(self, mask_decoder, num_tokens, rank):
        super().__init__()
        self.decoder = mask_decoder.requires_grad_(False)
        self.prompt = PGPPrompt(num_tokens, mask_decoder.transformer_dim, rank)
        self.prompt_mode = 'personal'
        self.mask_tokens_out = None
        self.decoder.transformer.register_forward_hook(self._record_mask_tokens)

    def _record_mask_tokens(self, module, inputs, output):
        # token 顺序为 [IoU token, mask token × 4, 稀疏提示 / prompt]
        self.mask_tokens_out = output[0][:, 1:1 + self.decoder.num_mask_tokens]

    def predict_masks(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings):
        if self.prompt_mode != 'none':
            prompt = self.prompt(self.prompt_mode)
            prompt = prompt.unsqueeze(0).expand(sparse_prompt_embeddings.shape[0], -1, -1)
            sparse_prompt_embeddings = torch.cat((sparse_prompt_embeddings, prompt), dim=1)
        return self.decoder.predict_masks(
            image_embeddings=image_embeddings, image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings, dense_prompt_embeddings=dense_prompt_embeddings)


def inject_sam_pgp(model, num_tokens, decoder_tokens, rank, paired_init=False):
    """冻结 SAMSegmenter 中 SAM 的三个组件，加编码器各层与解码器的 FedPGP prompt；沿用模型输出模式，统一协议无任务头。"""
    rng_state = torch.get_rng_state() if paired_init else None
    for component in (model.image_encoder, model.prompt_encoder, model.mask_decoder):
        component.requires_grad_(False)
    model.image_encoder.blocks = nn.ModuleList(
        PGPBlock(block, num_tokens, rank) for block in model.image_encoder.blocks)
    model.mask_decoder = PGPMaskDecoder(model.mask_decoder, decoder_tokens, rank)
    if paired_init:
        prompts = [block.prompt for block in model.image_encoder.blocks] + [model.mask_decoder.prompt]
        paired_normal_initialization([p.sigma for p in prompts],
                                     [factor for p in prompts for factor in (p.U, p.V)], rng_state)
    return model


def set_prompt_mode(model, mode):
    """切换所有带 prompt_mode 属性的模块（编码器各层与解码器）的前向模式。"""
    if mode not in PROMPT_MODES:
        raise ValueError(f'unknown prompt mode: {mode}')
    for module in model.modules():
        if hasattr(module, 'prompt_mode'):
            module.prompt_mode = mode


def pop_mask_tokens(model):
    """取出并清空最近一次前向记下的 mask token 嵌入，展平成每张图一个向量 (B, 4×256)。"""
    for module in model.modules():
        if getattr(module, 'mask_tokens_out', None) is not None:
            tokens, module.mask_tokens_out = module.mask_tokens_out, None
            return tokens.flatten(1)
    raise RuntimeError('no mask token embeddings were recorded; run a forward pass first')
