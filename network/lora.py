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


def inject_lora(visual, r: int = 8, alpha: float = 8.0):
    for block in visual.trunk.blocks:
        block.attn.qkv = LoRALinear(block.attn.qkv, r, alpha)
        block.attn.proj = LoRALinear(block.attn.proj, r, alpha)
    for name, p in visual.named_parameters():
        if 'lora_' not in name:
            p.requires_grad = False
    return visual


def inject_lora_frozen_a(visual, r: int = 8, alpha: float = 8.0):
    """FFA-LoRA injection: lora_A frozen, only lora_B trained."""
    for block in visual.trunk.blocks:
        block.attn.qkv = LoRALinearFrozenA(block.attn.qkv, r, alpha)
        block.attn.proj = LoRALinearFrozenA(block.attn.proj, r, alpha)
    for name, p in visual.named_parameters():
        if 'lora_B' not in name:
            p.requires_grad = False
    return visual
