"""Label-free C2A for a causal LLM: shared factorized hypernet after each FFN.

Condition only on image/question prefixes. Pooling teacher-forced answers
would leak future labels through the generated weights into earlier logits.
"""
import torch
from torch import nn
from torch.nn import functional as F


def prefix_mask(attention_mask, labels):
    answers = labels.ne(-100) & attention_mask.bool()
    if not answers.any(-1).all():
        raise ValueError('C2A training requires an answer in every example')
    first = answers.long().argmax(-1)
    positions = torch.arange(labels.shape[1], device=labels.device)
    mask = attention_mask.bool() & (positions[None] < first[:, None])
    if not mask.any(-1).all():
        raise ValueError('C2A requires a nonempty image/question prefix')
    return mask


def pool_context(hidden, mask):
    """Reference image: per-token L2, valid-prefix mean, then batch mean."""
    if mask is None or hidden.shape[:2] != mask.shape or not mask.any(-1).all():
        raise ValueError('C2A context mask missing, empty or inconsistent with FFN output')
    tokens = F.normalize(hidden.float(), dim=-1, eps=1e-12)
    tokens = tokens.masked_fill(~mask[..., None].bool(), 0.)
    examples = tokens.sum(1) / mask.sum(1, keepdim=True)
    return examples.mean(0, keepdim=True)


class C2AHyperNetwork(nn.Module):
    """One shared hypernet; generated down/up are tensors, not parameters.

    Preserve the source factorization, row normalization, adapter bias and
    shared bottleneck/output biases. Tie projections by transpose (paper
    Eq.6), correcting the released code's same-storage view/reshape.
    """
    def __init__(self, hidden_size, n_layers, rank=16, task_dim=8, con_dim=32, device=None):
        super().__init__()
        if min(hidden_size, n_layers, rank, task_dim, con_dim) < 1:
            raise ValueError('C2A dimensions must be positive')
        self.hidden_size, self.rank, self.task_dim = hidden_size, rank, task_dim
        self.hyper_lower = nn.Parameter(torch.empty(task_dim * rank, con_dim, device=device))
        self.hyper_higher = nn.Parameter(torch.empty(con_dim, hidden_size, device=device))
        nn.init.normal_(self.hyper_lower, std=.01)
        nn.init.normal_(self.hyper_higher, std=.01)
        # Official replacements are created AFTER loading the pretrained model:
        # embeddings/Linear keep PyTorch defaults, not BERT's initializer.
        self.layer_tokens = nn.Embedding(n_layers, task_dim, device=device)
        self.input_tokens = nn.Linear(hidden_size, task_dim, device=device)
        self.adapter_bias = nn.Parameter(torch.zeros(1, rank * hidden_size, device=device))
        self.bias1 = nn.Parameter(torch.zeros(1, 1, rank, device=device))
        self.bias2 = nn.Parameter(torch.zeros(1, 1, hidden_size, device=device))
        self.clear_context()

    def generate(self, context, layer_idx):
        # FP32 masters/normalization protect the small factorized hypernetwork.
        condition = self.input_tokens(context.float()) + self.layer_tokens.weight[layer_idx:layer_idx + 1]
        basis = (self.hyper_lower @ self.hyper_higher).view(self.task_dim, -1) + self.adapter_bias
        basis = F.normalize(basis, dim=-1, eps=1e-12)
        flat = condition @ basis
        down = flat.view(1, self.hidden_size, self.rank)  # row-vector convention x @ down
        up = down.transpose(-1, -2)
        return down, up, self.bias1, self.bias2

    def set_context(self, mask, prefill=False):
        self.context_mask = mask.bool()
        self.phase = 'prefill' if prefill else 'train'
        self.generated = {}

    def clear_context(self):
        # Transient request state is neither checkpointed nor transmitted.
        self.context_mask, self.phase, self.generated = None, 'idle', {}

    def use_cache(self):
        if self.phase != 'prefill' or len(self.generated) != self.layer_tokens.num_embeddings:
            raise RuntimeError('C2A decoding needs all layers of the current request prefill')
        self.context_mask, self.phase = None, 'decode'

    def adapt(self, hidden, layer_idx):
        if self.phase == 'decode':
            weights = self.generated[layer_idx]
        elif self.phase in ('train', 'prefill'):
            weights = self.generate(pool_context(hidden, self.context_mask), layer_idx)
            if self.phase == 'prefill':
                if torch.is_grad_enabled():
                    raise RuntimeError('C2A request caching is inference-only')
                self.generated[layer_idx] = weights
        else:
            raise RuntimeError('C2A forward requires explicit prefix context')
        down, up, b1, b2 = (w.to(hidden.dtype) for w in weights)
        return hidden + F.gelu(hidden @ down + b1) @ up + b2


class _C2AMLP(nn.Module):
    def __init__(self, mlp, hypernetwork, layer_idx):
        super().__init__()
        self.mlp, self.layer_idx = mlp, layer_idx
        # Register the shared module ONCE on MistralModel. A plain reference
        # also preserves identity under deepcopy without duplicate state keys.
        object.__setattr__(self, 'hypernetwork', hypernetwork)

    def forward(self, x):
        return self.hypernetwork.adapt(self.mlp(x), self.layer_idx)


def inject_c2a(mistral_model, rank=16, task_dim=8, con_dim=32):
    base = next(mistral_model.parameters())
    hyper = C2AHyperNetwork(mistral_model.config.hidden_size, len(mistral_model.layers),
                           rank, task_dim, con_dim, device=base.device)
    mistral_model.c2a_hypernet = hyper
    for index, layer in enumerate(mistral_model.layers):
        layer.mlp.requires_grad_(False)
        layer.mlp = _C2AMLP(layer.mlp, hyper, index)
    return hyper


def left_pad_embeddings(embeddings, mask):
    """Prepare variable-length prefixes for batched cached causal generation."""
    lengths = mask.sum(-1)
    if not (lengths > 0).all():
        raise ValueError('C2A generation requires nonempty prefixes')
    result = torch.zeros_like(embeddings)
    attention = torch.zeros_like(mask)
    for row, count in enumerate(lengths.tolist()):
        result[row, -count:] = embeddings[row, mask[row].bool()]
        attention[row, -count:] = 1
    positions = (attention.long().cumsum(-1) - 1).clamp_min(0)
    return result, attention, positions


@torch.no_grad()
def generate_c2a(hf_model, tokenizer, prepared, max_new_tokens=32):
    """One context per INPUT batch, fixed during generation, never gold answers.

    All rows, including already finished ones, retain the same prefill-derived
    adapters. Recomputing from partial output or reducing the active batch
    would change other rows' model partway through decoding.
    """
    embeddings, mask, _ = prepared
    if max_new_tokens <= 0:
        return [''] * embeddings.shape[0]
    embeddings, mask, positions = left_pad_embeddings(embeddings, mask)
    hyper = hf_model.model.c2a_hypernet
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id or 0
    answers = [[] for _ in range(len(embeddings))]
    done = torch.zeros(len(embeddings), dtype=torch.bool, device=embeddings.device)
    hyper.set_context(mask, prefill=True)
    try:
        output = hf_model(inputs_embeds=embeddings, attention_mask=mask, position_ids=positions,
                          use_cache=True, return_dict=True)
        hyper.use_cache()
        for step in range(max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            for row, value in enumerate(token.tolist()):
                if not done[row]:
                    answers[row].append(value)
            if eos is not None:
                done |= token.eq(eos)
            if done.all() or step + 1 == max_new_tokens:
                break
            mask = torch.cat((mask, (~done).to(mask.dtype)[:, None]), dim=1)
            output = hf_model(input_ids=token.masked_fill(done, pad)[:, None], attention_mask=mask,
                              position_ids=(mask.long().sum(-1) - 1).clamp_min(0)[:, None],
                              past_key_values=output.past_key_values, use_cache=True, return_dict=True)
        return [text.strip() for text in tokenizer.batch_decode(answers, skip_special_tokens=True)]
    finally:
        hyper.clear_context()
