"""FedDAT adapters and causal answer-token distillation for LLaVA."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class FedDATAdapter(nn.Module):
    """Source Adapter: biased Linear -> ReLU -> biased Linear, Normal(.02)."""
    def __init__(self, hidden_size, bottleneck, dtype=torch.float32, device=None):
        super().__init__()
        if bottleneck < 1:
            raise ValueError('FedDAT bottleneck must be positive')
        self.down = nn.Linear(hidden_size, bottleneck, dtype=dtype, device=device)
        self.up = nn.Linear(bottleneck, hidden_size, dtype=dtype, device=device)
        self.act = nn.ReLU()
        for layer in (self.down, self.up):
            nn.init.normal_(layer.weight, std=.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class _FedDATMLP(nn.Module):
    """Series adapter after the Mistral FFN; original block residual unchanged."""
    def __init__(self, mlp, adapter_s, adapter_s_hat, adapter_c):
        super().__init__()
        self.mlp, self.adapter_s = mlp, adapter_s
        self.adapter_s_hat, self.adapter_c = adapter_s_hat, adapter_c
        self.adapter_s_hat.requires_grad_(False)
        self._mode = 'global'

    def set_mode(self, mode):
        if mode not in ('global', 'dat', 'personal'):
            raise ValueError(f'Invalid FedDAT forward mode: {mode}')
        self._mode = mode

    def forward(self, x):
        h = self.mlp(x)
        if self._mode == 'global':
            return h + self.adapter_s(h)
        # Personal evaluation uses the actual DAT: the retained ROUND-START
        # frozen shared copy and local adapter, each with coefficient one half.
        return h + .5 * self.adapter_s_hat(h) + .5 * self.adapter_c(h)


def _inject_feddat(mistral_model, adapter_size):
    hidden = mistral_model.config.hidden_size
    for layer in mistral_model.layers:
        layer.mlp.requires_grad_(False)
        base = next(layer.mlp.parameters())
        shared = FedDATAdapter(hidden, adapter_size, base.dtype, base.device)
        private = FedDATAdapter(hidden, adapter_size, base.dtype, base.device)
        frozen = copy.deepcopy(shared).requires_grad_(False)
        layer.mlp = _FedDATMLP(layer.mlp, shared, frozen, private)
    return mistral_model


def answer_logits(hf_model, prepared):
    embeddings, mask, labels = prepared
    selected = labels[:, 1:].ne(-100) & mask[:, 1:].bool()
    if not selected.any(dim=1).all():
        raise ValueError('FedDAT requires at least one answer token per example')
    output = hf_model.model(inputs_embeds=embeddings, attention_mask=mask,
                            use_cache=False, return_dict=True)
    # Causal shift: logits at t-1 predict label at t. Never distill at the
    # current answer embedding or at image/question/prompt/padding positions.
    hidden = output.last_hidden_state[:, :-1][selected]
    return hf_model.lm_head(hidden), labels[:, 1:][selected]


def distillation_loss(student_logits, teacher_logits, temperature=3.):
    """T^2 KL(student || stopgrad(teacher)), as in the paper/user images.

    The published torch.kl_div call implements the opposite direction; this
    explicit difference is recorded in the experiment recipe.
    """
    log_p = F.log_softmax(student_logits.float() / temperature, dim=-1)
    log_q = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean() * temperature ** 2


def stage_objective(logits, targets, teacher_logits, coefficient=1., temperature=3.):
    task = F.cross_entropy(logits.float(), targets)
    kd = distillation_loss(logits, teacher_logits, temperature)
    # Published trainer divides the whole (CE + KL) objective by 2.
    return (task + coefficient * kd) / 2, task, kd
