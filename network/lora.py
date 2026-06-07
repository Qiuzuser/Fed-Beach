import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0):
        super(LoRALinear, self).__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class LoRALinearFrozenA(nn.Module):
    """FFA-LoRA variant: lora_A is fixed random (not trained), only lora_B is trainable."""
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0):
        super(LoRALinearFrozenA, self).__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, linear.in_features), requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class LoRAQVLinear(nn.Module):
    """LoRA applied only to Q and V portions of a fused QKV linear layer.

    For timm ViT: qkv = Linear(dim, dim*3) outputs [Q, K, V] concatenated.
    This applies LoRA only to the Q and V slices (skipping K), matching the
    default PEFT behavior of target_modules=['query', 'value'].
    """
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0,
                 dropout: float = 0.0):
        super(LoRAQVLinear, self).__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        in_features = linear.in_features
        out_features = linear.out_features
        self.head_dim = out_features // 3  # each of Q, K, V has this dim

        # Separate LoRA for Q and V
        self.lora_A_q = nn.Parameter(torch.empty(r, in_features))
        self.lora_B_q = nn.Parameter(torch.zeros(self.head_dim, r))
        self.lora_A_v = nn.Parameter(torch.empty(r, in_features))
        self.lora_B_v = nn.Parameter(torch.zeros(self.head_dim, r))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        out = self.linear(x)
        x_drop = self.dropout(x)
        # LoRA delta for Q
        dq = (x_drop @ self.lora_A_q.t() @ self.lora_B_q.t()) * self.scale
        # LoRA delta for V
        dv = (x_drop @ self.lora_A_v.t() @ self.lora_B_v.t()) * self.scale
        # Apply: out is [Q, K, V] along last dim
        out[..., :self.head_dim] += dq
        out[..., 2 * self.head_dim:] += dv
        return out


class LoRAQVLinearFrozenA(nn.Module):
    """FFA-LoRA variant of LoRAQVLinear: lora_A frozen, only lora_B trained."""
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0,
                 dropout: float = 0.0):
        super(LoRAQVLinearFrozenA, self).__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        in_features = linear.in_features
        out_features = linear.out_features
        self.head_dim = out_features // 3

        self.lora_A_q = nn.Parameter(torch.empty(r, in_features), requires_grad=False)
        self.lora_B_q = nn.Parameter(torch.zeros(self.head_dim, r))
        self.lora_A_v = nn.Parameter(torch.empty(r, in_features), requires_grad=False)
        self.lora_B_v = nn.Parameter(torch.zeros(self.head_dim, r))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        out = self.linear(x)
        x_drop = self.dropout(x)
        dq = (x_drop @ self.lora_A_q.t() @ self.lora_B_q.t()) * self.scale
        dv = (x_drop @ self.lora_A_v.t() @ self.lora_B_v.t()) * self.scale
        out[..., :self.head_dim] += dq
        out[..., 2 * self.head_dim:] += dv
        return out


def inject_lora(visual, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
    """Inject LoRA on Q and V only (no K, no proj), matching PEFT default."""
    for block in visual.trunk.blocks:
        block.attn.qkv = LoRAQVLinear(block.attn.qkv, r, alpha, dropout)
    for name, p in visual.named_parameters():
        if 'lora_' not in name:
            p.requires_grad = False
    return visual


def inject_lora_frozen_a(visual, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
    """FFA-LoRA injection: lora_A frozen, only lora_B trained. Q and V only."""
    for block in visual.trunk.blocks:
        block.attn.qkv = LoRAQVLinearFrozenA(block.attn.qkv, r, alpha, dropout)
    for name, p in visual.named_parameters():
        if 'lora_B' not in name:
            p.requires_grad = False
    return visual
