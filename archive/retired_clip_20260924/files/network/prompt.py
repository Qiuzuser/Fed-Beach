import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptedViTEncoder(nn.Module):
    """Shallow VPT: prepends n_ctx learnable prompt tokens to BiomedCLIP ViT input sequence.

    Pipeline (verified against BiomedCLIP ViT-B/16 architecture):
      patch_embed → _pos_embed → [inject prompts after CLS] →
      patch_drop → norm_pre → blocks → norm →
      forward_head(pre_logits=True) [CLS pool, 768-dim] → v.head [512-dim]

    The entire ViT backbone is frozen; only prompt_tokens are trainable.
    Analogous to CoOp context vectors but applied to the visual encoder.
    """

    def __init__(self, visual, n_ctx: int = 16):
        super(PromptedViTEncoder, self).__init__()
        self.visual = visual
        for p in self.visual.parameters():
            p.requires_grad = False

        embed_dim = visual.trunk.embed_dim
        self.prompt_tokens = nn.Parameter(torch.empty(n_ctx, embed_dim))
        nn.init.normal_(self.prompt_tokens, std=0.02)
        self.n_ctx = n_ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trunk = self.visual.trunk
        B = x.shape[0]

        x = trunk.patch_embed(x)
        x = trunk._pos_embed(x)
        x = trunk.patch_drop(x)
        x = trunk.norm_pre(x)

        prompts = self.prompt_tokens.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([x[:, :1, :], prompts, x[:, 1:, :]], dim=1)

        x = trunk.blocks(x)
        x = trunk.norm(x)

        x = trunk.forward_head(x, pre_logits=True)

        x = self.visual.head(x)
        return x


class OTPViTEncoder(nn.Module):
    """FedOTP encoder: shallow VPT with separate global and local prompt slots.

    Global prompts (global_tokens): aggregated across clients each round.
    Local  prompts (local_tokens):  private per-client, never shared.
    Both are prepended after the CLS token before the transformer blocks.
    An OT-based coupling loss between global and local prompts is computed
    externally (in the algorithm) via sinkhorn_loss().
    """

    def __init__(self, visual, n_global: int = 8, n_local: int = 8):
        super(OTPViTEncoder, self).__init__()
        self.visual = visual
        for p in self.visual.parameters():
            p.requires_grad = False

        embed_dim = visual.trunk.embed_dim
        self.n_global = n_global
        self.n_local = n_local

        self.global_tokens = nn.Parameter(torch.empty(n_global, embed_dim))
        self.local_tokens = nn.Parameter(torch.empty(n_local, embed_dim))
        nn.init.normal_(self.global_tokens, std=0.02)
        nn.init.normal_(self.local_tokens, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trunk = self.visual.trunk
        B = x.shape[0]

        x = trunk.patch_embed(x)
        x = trunk._pos_embed(x)
        x = trunk.patch_drop(x)
        x = trunk.norm_pre(x)

        g = self.global_tokens.unsqueeze(0).expand(B, -1, -1)
        l = self.local_tokens.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([x[:, :1, :], g, l, x[:, 1:, :]], dim=1)

        x = trunk.blocks(x)
        x = trunk.norm(x)

        x = trunk.forward_head(x, pre_logits=True)
        x = self.visual.head(x)
        return x


class APTViTEncoder(nn.Module):
    """FedAPT encoder: global prompts adapted by local context via cross-attention.

    Global prompts (global_tokens): aggregated across clients each round (FedAvg).
    Local  context (local_context):  private per-client, never shared.
    Prompt adapter (prompt_adapter): private cross-attention that refines global
      prompts using local domain context (Q=global, K/V=local).
    The adapted prompts are prepended after the CLS token before the transformer.

    Reference: "Federated Adaptive Prompt Tuning for Multi-Domain Collaborative
    Learning", AAAI 2024 (arXiv:2211.07864).
    """

    def __init__(self, visual, n_global: int = 8, n_local: int = 8, num_heads: int = 4):
        super(APTViTEncoder, self).__init__()
        self.visual = visual
        for p in self.visual.parameters():
            p.requires_grad = False

        embed_dim = visual.trunk.embed_dim
        self.n_global = n_global
        self.n_local = n_local

        self.global_tokens = nn.Parameter(torch.empty(n_global, embed_dim))
        nn.init.normal_(self.global_tokens, std=0.02)

        self.local_context = nn.Parameter(torch.empty(n_local, embed_dim))
        nn.init.normal_(self.local_context, std=0.02)

        self.prompt_adapter = nn.MultiheadAttention(
            embed_dim, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trunk = self.visual.trunk
        B = x.shape[0]

        x = trunk.patch_embed(x)
        x = trunk._pos_embed(x)
        x = trunk.patch_drop(x)
        x = trunk.norm_pre(x)

        g = self.global_tokens.unsqueeze(0)
        lc = self.local_context.unsqueeze(0)
        adapted, _ = self.prompt_adapter(g, lc, lc)
        adapted = (g + adapted).expand(B, -1, -1)

        x = torch.cat([x[:, :1, :], adapted, x[:, 1:, :]], dim=1)

        x = trunk.blocks(x)
        x = trunk.norm(x)
        x = trunk.forward_head(x, pre_logits=True)
        x = self.visual.head(x)
        return x


def sinkhorn_loss(A: torch.Tensor, B: torch.Tensor,
                  eps: float = 0.1, n_iters: int = 50) -> torch.Tensor:
    """Sinkhorn-regularized optimal transport distance between two sets of vectors.

    Args:
        A: (n, d) global prompt tokens
        B: (m, d) local  prompt tokens
        eps: entropy regularisation strength
        n_iters: number of Sinkhorn iterations
    Returns:
        scalar OT loss
    """
    n, m = A.shape[0], B.shape[0]

    A_norm = F.normalize(A, dim=-1)
    B_norm = F.normalize(B, dim=-1)
    C = 1.0 - A_norm @ B_norm.t()

    log_mu = torch.full((n,), -torch.log(torch.tensor(float(n))),
                        device=A.device, dtype=A.dtype)
    log_nu = torch.full((m,), -torch.log(torch.tensor(float(m))),
                        device=A.device, dtype=A.dtype)

    log_K = -C / eps

    u = torch.zeros(n, device=A.device, dtype=A.dtype)
    for _ in range(n_iters):
        v = log_nu - torch.logsumexp(log_K + u.unsqueeze(1), dim=0)
        u = log_mu - torch.logsumexp(log_K + v.unsqueeze(0), dim=1)

    log_T = log_K + u.unsqueeze(1) + v.unsqueeze(0)
    T = log_T.exp()

    loss = (T * C).sum()
    return loss
