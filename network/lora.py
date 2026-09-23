import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0,
                 dropout: float = 0.0, use_rslora: bool = False):
        super(LoRALinear, self).__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / (math.sqrt(r) if use_rslora else r)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.linear(x) + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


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


class LoRAQKVLinear(nn.Module):
    """LoRA for all three portions of a fused QKV linear layer."""
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0,
                 dropout: float = 0.0, freeze_a: bool = False,
                 use_rslora: bool = False, independent_dropout: bool = False):
        super(LoRAQKVLinear, self).__init__()
        if linear.out_features % 3 != 0:
            raise ValueError('Fused QKV output size must be divisible by three')
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / (math.sqrt(r) if use_rslora else r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.independent_dropout = independent_dropout
        in_features = linear.in_features
        self.head_dim = linear.out_features // 3

        self.lora_A_q = nn.Parameter(torch.empty(r, in_features), requires_grad=not freeze_a)
        self.lora_B_q = nn.Parameter(torch.zeros(self.head_dim, r))
        self.lora_A_k = nn.Parameter(torch.empty(r, in_features), requires_grad=not freeze_a)
        self.lora_B_k = nn.Parameter(torch.zeros(self.head_dim, r))
        self.lora_A_v = nn.Parameter(torch.empty(r, in_features), requires_grad=not freeze_a)
        self.lora_B_v = nn.Parameter(torch.zeros(self.head_dim, r))
        nn.init.kaiming_uniform_(self.lora_A_q, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_k, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v, a=math.sqrt(5))

    def forward(self, x):
        out = self.linear(x)
        x_drop = self.dropout(x)
        dq = (x_drop @ self.lora_A_q.t() @ self.lora_B_q.t()) * self.scale
        if self.independent_dropout:
            x_drop = self.dropout(x)
        dk = (x_drop @ self.lora_A_k.t() @ self.lora_B_k.t()) * self.scale
        if self.independent_dropout:
            x_drop = self.dropout(x)
        dv = (x_drop @ self.lora_A_v.t() @ self.lora_B_v.t()) * self.scale
        return out + torch.cat((dq, dk, dv), dim=-1)


class LoRAQKVLinearFrozenA(LoRAQKVLinear):
    """FFA-LoRA variant of fused QKV LoRA with only B trainable."""
    def __init__(self, linear: nn.Linear, r: int, alpha: float = 1.0,
                 dropout: float = 0.0):
        super(LoRAQKVLinearFrozenA, self).__init__(
            linear, r, alpha, dropout, freeze_a=True)


def _inject_text_attention(text_transformer, linear_cls, r, alpha, **kwargs):
    for layer in text_transformer.encoder.layer:
        attention = layer.attention.self
        attention.query = linear_cls(attention.query, r, alpha, **kwargs)
        attention.key = linear_cls(attention.key, r, alpha, **kwargs)
        attention.value = linear_cls(attention.value, r, alpha, **kwargs)


def _inject_lora(visual, text_transformer, visual_cls, text_cls,
                 r, alpha, dropout, train_a, official_clip_lora=False,
                 official_fedsa_lora=False):
    # Official CLIP-LoRA uses alpha/sqrt(r) and separate input dropout draws
    # for Q, K and V in both towers. Keep other algorithms' settings intact.
    if official_clip_lora and official_fedsa_lora:
        raise ValueError('CLIP-LoRA and FedSA-LoRA use different scaling recipes')
    # FedSA's PEFT LoRA uses alpha/r, with independent dropout on every
    # projection, including the text tower. FFA keeps its existing behavior.
    dual_dropout = official_clip_lora or official_fedsa_lora
    visual_kwargs = ({'use_rslora': official_clip_lora, 'independent_dropout': True}
                     if dual_dropout else {})
    text_kwargs = ({'dropout': dropout, 'use_rslora': official_clip_lora}
                   if dual_dropout else {})
    for block in visual.trunk.blocks:
        block.attn.qkv = visual_cls(block.attn.qkv, r, alpha, dropout, **visual_kwargs)
    for name, p in visual.named_parameters():
        p.requires_grad = 'lora_B' in name or (train_a and 'lora_A' in name)

    if text_transformer is None:
        return visual

    _inject_text_attention(text_transformer, text_cls, r, alpha, **text_kwargs)
    for name, p in text_transformer.named_parameters():
        p.requires_grad = 'lora_B' in name or (train_a and 'lora_A' in name)
    return visual, text_transformer


def inject_lora(visual, r: int = 8, alpha: float = 16.0,
                dropout: float = 0.05, text_transformer=None,
                official_clip_lora: bool = False,
                official_fedsa_lora: bool = False):
    return _inject_lora(
        visual, text_transformer, LoRAQKVLinear, LoRALinear,
        r, alpha, dropout, train_a=True, official_clip_lora=official_clip_lora,
        official_fedsa_lora=official_fedsa_lora)


def inject_lora_frozen_a(visual, r: int = 8, alpha: float = 16.0,
                         dropout: float = 0.05, text_transformer=None):
    return _inject_lora(
        visual, text_transformer, LoRAQKVLinearFrozenA, LoRALinearFrozenA,
        r, alpha, dropout, train_a=False)
