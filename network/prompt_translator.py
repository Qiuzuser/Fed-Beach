"""PromptTranslator: Cross-Attention based prompt generator for FedTPG.

Adapted from the official FedTPG implementation (ICLR 2024):
  /public/qky/fed/FedTPG/model/prompt_net.py

The original code is under GNU AGPLv3 licence (Bosch GmbH).
This adaptation removes the GPU-device argument, uses float32 throughout,
and accepts arbitrary prompt_dim / textemb_dim to support BiomedCLIP whose
text-encoder embedding space (768-d PubMedBERT tokens) differs from the
final CLIP projection space (512-d).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if context_dim is not None else None

    def forward(self, x_q, x_kv=None, **kwargs):
        x_q = self.norm(x_q)
        x_kv = self.norm_context(x_kv) if x_kv is not None else x_q
        return self.fn(x_q, x_kv, x_kv, **kwargs)


class _GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class _FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * mult * 2),
            _GEGLU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x):
        return self.net(x)


class _CrossAttention(nn.Module):
    """Latent cross-attention: soft_prompt (latent) attends to text embeddings (data)."""

    def __init__(self, latent_dim, kv_dim, cross_heads=4, dropout=0.0):
        super().__init__()
        self.cross_attend = _PreNorm(
            latent_dim,
            nn.MultiheadAttention(latent_dim, num_heads=cross_heads,
                                  kdim=kv_dim, vdim=kv_dim,
                                  dropout=dropout, batch_first=True),
            context_dim=kv_dim,
        )
        self.ff = _FeedForward(latent_dim)

    def forward(self, data, soft_prompt):
        b = data.shape[0]
        x = repeat(soft_prompt, 'n d -> b n d', b=b)
        x, _ = self.cross_attend(x, data)
        x = self.ff(x) + x
        return x


class _SelfAttention(nn.Module):
    def __init__(self, depth, latent_dim, heads=4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _PreNorm(latent_dim,
                         nn.MultiheadAttention(latent_dim, num_heads=heads,
                                               batch_first=True)),
                _FeedForward(latent_dim),
            ])
            for _ in range(depth)
        ])

    def forward(self, x):
        for self_attn, ff in self.layers:
            x = self_attn(x)[0] + x
            x = ff(x) + x
        return x


# ---------------------------------------------------------------------------
# PromptTranslator (meta-net)
# ---------------------------------------------------------------------------

class PromptTranslator(nn.Module):
    """Generates context-prompt vectors from class-name text features.

    Args:
        prompt_len   (int): number of context tokens per depth level  (N_CTX).
        prompt_depth (int): number of depth levels (D_CTX).
        prompt_dim   (int): dimension of generated context vectors.
                            For BiomedCLIP this should match the BERT word
                            embedding dimension (e.g. 768 for PubMedBERT-base).
        depth        (int): number of self-attention refinement layers.
        cross_heads  (int): number of cross-attention heads.
        self_heads   (int): number of self-attention heads.
        textemb_dim  (int): dimension of input text embeddings (CLIP feat dim,
                            typically 512).

    Forward input:
        text_emb  (Tensor): shape (1, num_classes, textemb_dim) – normalised
                            class-name text features from the frozen CLIP
                            text encoder.

    Returns:
        (text_ctx, vis_ctx): each of shape (prompt_depth, prompt_len, prompt_dim).
                             In the original paper vis_ctx == text_ctx.
    """

    def __init__(
        self,
        prompt_len: int = 4,
        prompt_depth: int = 1,
        prompt_dim: int = 512,
        depth: int = 0,
        cross_heads: int = 4,
        self_heads: int = 4,
        textemb_dim: int = 512,
    ):
        super().__init__()
        self.prompt_len = prompt_len
        self.prompt_depth = prompt_depth
        self.depth = depth

        soft_prompt = torch.empty(prompt_len * prompt_depth, prompt_dim)
        nn.init.normal_(soft_prompt, std=0.02)
        self.soft_prompt = nn.Parameter(soft_prompt)

        self.encoder = _CrossAttention(
            latent_dim=prompt_dim,
            kv_dim=textemb_dim,
            cross_heads=cross_heads,
        )
        if depth > 0:
            self.transformer = _SelfAttention(depth=depth, latent_dim=prompt_dim,
                                              heads=self_heads)

    def forward(self, text_emb: torch.Tensor):
        # text_emb: (B, num_classes, textemb_dim)
        prompt = self.encoder(text_emb, self.soft_prompt)  # (B, prompt_len*prompt_depth, prompt_dim)
        if self.depth > 0:
            prompt = self.transformer(prompt)
        prompt = prompt.reshape(self.prompt_depth, self.prompt_len, -1)
        return prompt, prompt  # (text_ctx, vis_ctx)
