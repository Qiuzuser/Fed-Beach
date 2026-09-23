"""
LLaVA-Med v1.5 (Mistral-7B) wrapper for federated VLM experiments.

Uses the OFFICIAL llava package (github.com/microsoft/LLaVA-Med) model class
`LlavaMistralForCausalLM`, loaded fully offline:
  - The CLIP vision-tower weights are extracted from the checkpoint into a local
    dir (see VLM/extract_clip.py) and `config.mm_vision_tower` is repointed there,
    so NO hub download happens on the compute node.

Trains only:
  - connector : model.model.mm_projector  (mlp2x_gelu: Linear-GELU-Linear)
  - LLM       : method-specific LoRA projections or full parameters [fullft]
The CLIP vision tower is ALWAYS frozen.

Prompt format : mistral_instruct  ->  "[INST] <image>\n{q} [/INST] {a}</s>"
Image token   : IMAGE_TOKEN_INDEX = -200 placeholder (official scheme); the model
                replaces it with 576 projected CLIP patch features at forward time.

Public interface (consumed by alg/base_vlm.py, util/train_vlm.py) is unchanged:
  forward_loss / generate_answers / trainable_state_dict / load_trainable_state_dict
  / lora_a_state_dict / lora_b_state_dict / connector_state_dict / count_trainable_params
  / input_device / build_llava_med
"""

import os
import torch
import torch.nn as nn
from typing import Optional

from transformers import AutoTokenizer, AutoConfig

# Importing the llava model registers `llava_mistral` with AutoConfig/AutoModel.
from llava.model import LlavaMistralForCausalLM            # noqa: F401
from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, process_images

DEFAULT_MODEL = '/data/zlh/models/llava-med-v1.5-mistral-7b'
LOCAL_CLIP    = '/data/zlh/models/clip-vit-large-patch14-336'
_LORA_TARGETS = ('q_proj', 'v_proj')
_FEDAVG_LORA_TARGETS = (
    'q_proj', 'k_proj', 'v_proj', 'o_proj',
    'gate_proj', 'up_proj', 'down_proj',
)
_CONV_MODE    = 'mistral_instruct'


# ─────────────────────── Prefix KV encoder for FedPepTAO ─────────────

class PrefixEncoder(nn.Module):
    """Learnable prefix key-value cache entries for all Mistral decoder layers.

    Stores one flat embedding per prefix token that encodes K and V for every
    layer.  Shape per token: n_layers × 2 × n_kv_heads × head_dim.

    Output of forward(): (batch, n_prefix, n_layers * 2 * n_kv_heads * head_dim)
    Caller (get_prompt) reshapes this into the past_key_values tuple format.
    """

    def __init__(self, n_prefix: int, n_layers: int,
                 n_kv_heads: int, head_dim: int,
                 dtype: torch.dtype, device):
        super().__init__()
        self.n_prefix = n_prefix
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        embed_dim = n_layers * 2 * n_kv_heads * head_dim
        self.embedding = nn.Embedding(n_prefix, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.embedding.weight.data = self.embedding.weight.data.to(
            dtype=dtype, device=device)

    def forward(self, prefix_tokens: torch.Tensor) -> torch.Tensor:
        # prefix_tokens: (batch, n_prefix)  long
        return self.embedding(prefix_tokens)


# ─────────────────── Bottleneck Adapter for LLM-Adapters ────────────

class _BottleneckAdapter(nn.Module):
    """Series Bottleneck Adapter (Houlsby et al. 2019 / LLM-Adapters style).

    Inserted after the MLP sub-layer in each decoder layer:
        new_output = mlp(x) + adapter(mlp(x))

    Architecture: Linear(d→r) → GELU → Linear(r→d)
    Near-zero init (up.weight = 0) so training starts with identity-like MLP.
    """

    def __init__(self, in_features: int, adapter_size: int,
                 dtype: torch.dtype = torch.float32, device=None):
        super().__init__()
        self.down = nn.Linear(in_features, adapter_size, bias=True,
                               dtype=dtype, device=device)
        self.act  = nn.GELU()
        self.up   = nn.Linear(adapter_size, in_features, bias=True,
                               dtype=dtype, device=device)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x)))


class _AdaptedMLP(nn.Module):
    """Wraps a MistralMLP with a series bottleneck adapter."""

    def __init__(self, mlp: nn.Module, adapter: _BottleneckAdapter):
        super().__init__()
        self.mlp     = mlp
        self.adapter = adapter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mlp_out = self.mlp(x)
        return mlp_out + self.adapter(mlp_out)


def _inject_adapter(mistral_model, adapter_size: int):
    """Wrap each decoder layer's MLP with a series bottleneck adapter.

    The original MLP parameters are frozen; only the _BottleneckAdapter
    weights are trainable. The adapter sits at layer.mlp.adapter so its
    parameters appear in hf_model.named_parameters() under the key
    'model.layers.{i}.mlp.adapter.{down|up}.{weight|bias}'.
    """
    cfg         = mistral_model.config
    hidden_size = cfg.hidden_size
    dtype       = next(mistral_model.parameters()).dtype
    dev         = next(mistral_model.parameters()).device

    for layer in mistral_model.layers:
        for p in layer.mlp.parameters():
            p.requires_grad = False
        adapter      = _BottleneckAdapter(hidden_size, adapter_size, dtype=dtype, device=dev)
        layer.mlp    = _AdaptedMLP(layer.mlp, adapter)

    return mistral_model


# ─────────────────── FedDAT Dual-Adapter MLP ────────────────────────

class _FedDATMLP(nn.Module):
    """MistralMLP wrapped with Dual-Adapter Teacher (DAT) for FedDAT.

    Three adapter instances share the same bottleneck architecture:
      adapter_s    : shared/global — communicated via FedAvg each round
      adapter_s_hat: frozen copy of adapter_s — updated at the start of each
                     local training round; captures client-agnostic knowledge
      adapter_c    : local/personal — never communicated; captures client-
                     specific knowledge

    Three forward modes
    -------------------
    'global'  : output = mlp(x) + adapter_s(mlp(x))
                Server/global eval and As gradient update.
    'dat'     : output = mlp(x) + 0.5*adapter_s_hat(mlp(x)) + 0.5*adapter_c(mlp(x))
                DAT training pass for Ac update (uses frozen Âs as teacher).
    'personal': output = mlp(x) + adapter_s(mlp(x)) + adapter_c(mlp(x))
                Personalized client inference — fuses global and local adapters.
    """

    def __init__(self, mlp: nn.Module,
                 adapter_s:     '_BottleneckAdapter',
                 adapter_s_hat: '_BottleneckAdapter',
                 adapter_c:     '_BottleneckAdapter'):
        super().__init__()
        self.mlp           = mlp
        self.adapter_s     = adapter_s
        self.adapter_s_hat = adapter_s_hat
        self.adapter_c     = adapter_c
        self._mode         = 'global'

    def set_mode(self, mode: str):
        self._mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mlp_out = self.mlp(x)
        if self._mode == 'global':
            return mlp_out + self.adapter_s(mlp_out)
        if self._mode == 'personal':
            # Personalized inference: global + local adapters fused equally
            return mlp_out + self.adapter_s(mlp_out) + self.adapter_c(mlp_out)
        # 'dat': frozen Âs + trainable Ac, equal weight 0.5 + 0.5
        return (mlp_out
                + 0.5 * self.adapter_s_hat(mlp_out)
                + 0.5 * self.adapter_c(mlp_out))


def _inject_feddat(mistral_model, adapter_size: int):
    """Replace each decoder layer's MLP with a FedDAT dual-adapter variant.

    adapter_s and adapter_c are initialised independently (both near-zero).
    adapter_s_hat is a frozen copy of adapter_s at init time (both zero).
    """
    cfg         = mistral_model.config
    hidden_size = cfg.hidden_size
    dtype       = next(mistral_model.parameters()).dtype
    dev         = next(mistral_model.parameters()).device

    for layer in mistral_model.layers:
        for p in layer.mlp.parameters():
            p.requires_grad = False

        adapter_s     = _BottleneckAdapter(hidden_size, adapter_size, dtype=dtype, device=dev)
        adapter_s_hat = _BottleneckAdapter(hidden_size, adapter_size, dtype=dtype, device=dev)
        adapter_c     = _BottleneckAdapter(hidden_size, adapter_size, dtype=dtype, device=dev)

        # Initialise hat as a copy of s (both zero at init, stays consistent)
        with torch.no_grad():
            for p_s, p_hat in zip(adapter_s.parameters(), adapter_s_hat.parameters()):
                p_hat.data.copy_(p_s.data)

        # adapter_s_hat is always frozen (never trained, never communicated)
        for p in adapter_s_hat.parameters():
            p.requires_grad = False

        layer.mlp = _FedDATMLP(layer.mlp, adapter_s, adapter_s_hat, adapter_c)

    return mistral_model


# ─────────────────────── LoRA for Mistral-7B ───────────────────────

class _LoRALinear(nn.Module):
    """LoRA applied to a single nn.Linear. Base weight frozen."""

    def __init__(self, linear: nn.Linear, r: int, alpha: float, freeze_a: bool = False):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        # LoRA params must match the base linear's dtype/device (bf16/fp16),
        # otherwise the matmul x @ A^T @ B^T raises a dtype mismatch.
        dt = self.linear.weight.dtype
        dev = self.linear.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(r, linear.in_features, dtype=dt, device=dev),
            requires_grad=not freeze_a)
        self.lora_B = nn.Parameter(
            torch.zeros(linear.out_features, r, dtype=dt, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=(5 ** 0.5))

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def _inject_lora(mistral_model, r: int, alpha: float, freeze_a: bool = False,
                 target_modules=_LORA_TARGETS):
    """Replace selected attention and MLP projections with LoRA variants."""
    for layer in mistral_model.layers:
        for module in (layer.self_attn, layer.mlp):
            for mod_name in target_modules:
                if not hasattr(module, mod_name):
                    continue
                orig = getattr(module, mod_name)
                if isinstance(orig, _LoRALinear):
                    continue
                setattr(module, mod_name, _LoRALinear(orig, r, alpha, freeze_a))
    return mistral_model


# ─────────────────────── Model wrapper ───────────────────────

class LLaVAMedModel(nn.Module):
    """Thin wrapper around the official LlavaMistralForCausalLM.

    mode:
      'zeroshot'   – nothing trainable, inference only
      'fullft'     – connector + full LLM trainable
      'lora'       – connector + LoRA A/B on attention Q/V
      'fedavglora' – connector + LoRA A/B on attention Q/K/V/O and MLP gate/up/down
      'ffalora'    – connector + frozen-A FFA-LoRA on attention Q/V
      'bitfit'     – connector trainable; bias-only params in LLM (BitFit)
      'adapter'   – connector trainable; bottleneck series adapters after each MLP (LLM-Adapters)
      'feddat'    – connector + dual adapters (global As + local Ac) with MKD (FedDAT)
      'prompt'    – soft prefix-prompt embeddings only (PromptFL)
      'fedpeptao' – prefix KV cache only (FedPepTAO)
      'surgical'  – connector + first surgical_n_layers decoder layers, full params (Surgical FT)
      'fedselect' – connector + ALL LLM decoder layers (same as fullft); per-round gradient-based
                    layer selection and gradient masking are handled by fedselect_vlm
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, mode: str = 'lora',
                 lora_r: int = 8, lora_alpha: float = 16.0,
                 n_prompt: int = 16,
                 n_prefix_tokens: int = 20,
                 prompt_layer_list: Optional[list] = None,
                 adapter_size: int = 64,
                 dat_alpha: float = 0.5,
                 dat_beta: float = 0.5,
                 surgical_n_layers: int = 8,
                 torch_dtype=torch.float16, device_map: Optional[str] = None,
                 gradient_checkpointing: bool = True):
        super().__init__()

        # Build config and repoint the vision tower to the LOCAL extracted CLIP
        # so loading is fully offline.
        config = AutoConfig.from_pretrained(model_name)
        if os.path.isdir(LOCAL_CLIP):
            config.mm_vision_tower = LOCAL_CLIP

        model = LlavaMistralForCausalLM.from_pretrained(
            model_name,
            config=config,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map=device_map,
        )

        # Instantiate + freeze the CLIP vision tower (loads from LOCAL_CLIP).
        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.requires_grad_(False)
        if device_map is not None:
            vision_tower.to(device='cuda:0', dtype=torch_dtype)
        else:
            vision_tower.to(dtype=torch_dtype)
        model.model.mm_projector.to(dtype=torch_dtype)

        # Gradient checkpointing (saves activation memory at ~30% speed cost).
        # Disabled for fedpeptao (uses past_key_values that GC zeroes out) and
        # for feddat (two forward passes with mode-switching; GC would recompute
        # with wrong mode during backward).
        if gradient_checkpointing and mode not in ('zeroshot', 'fedpeptao', 'feddat'):
            model.config.use_cache = False
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, 'enable_input_require_grads'):
                model.enable_input_require_grads()

        self.hf_model = model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = (self.tokenizer.unk_token
                                        or self.tokenizer.eos_token)
        self.image_processor = vision_tower.image_processor

        self.mode = mode
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.n_prompt = n_prompt
        self.n_prefix_tokens = n_prefix_tokens
        self.adapter_size = adapter_size
        self.dat_alpha    = dat_alpha
        self.dat_beta     = dat_beta
        # prompt_layer_list: which layers participate in global aggregation.
        # None = all layers (no selection / standard prefix tuning).
        n_layers = self.hf_model.config.num_hidden_layers
        self.prompt_layer_list = (list(range(n_layers))
                                  if prompt_layer_list is None
                                  else list(prompt_layer_list))
        self._surgical_n_layers = surgical_n_layers
        self._apply_mode(mode, lora_r, lora_alpha, adapter_size)

    # ── trainable-parameter selection ───────────────────────────────
    def _apply_mode(self, mode: str, r: int, alpha: float, adapter_size: int = 64):
        for p in self.hf_model.parameters():
            p.requires_grad = False
        if mode == 'zeroshot':
            return

        if mode == 'prompt':
            # PromptFL: learnable prefix-prompt embeddings only.
            # All hf_model weights stay frozen; only n_prompt soft tokens are trained.
            hidden_size = self.hf_model.config.hidden_size
            dtype = self.hf_model.dtype
            dev = next(self.hf_model.parameters()).device
            # Initialise from the mean embedding for a warm, stable starting point.
            with torch.no_grad():
                emb_w = self.hf_model.model.embed_tokens.weight.float()
                emb_mean = emb_w.mean(dim=0)  # (hidden_size,)
                init = emb_mean.unsqueeze(0).expand(self.n_prompt, -1).clone()
                init = init + 0.02 * torch.randn(self.n_prompt, hidden_size)
            self.prompt_embeddings = nn.Parameter(
                init.to(dtype=dtype, device=dev))
            return

        if mode == 'fedpeptao':
            # FedPepTAO: per-layer prefix KV cache. Foundation model fully frozen.
            # Only PrefixEncoder parameters are trained and communicated.
            cfg = self.hf_model.config
            n_layers  = cfg.num_hidden_layers         # 32
            n_kv      = getattr(cfg, 'num_key_value_heads',
                                 cfg.num_attention_heads)  # 8 (GQA)
            head_dim  = cfg.hidden_size // cfg.num_attention_heads  # 128
            dtype     = self.hf_model.dtype
            dev       = next(self.hf_model.parameters()).device
            self.prefix_encoder = PrefixEncoder(
                self.n_prefix_tokens, n_layers, n_kv, head_dim, dtype, dev)
            # Fixed index buffer — never a parameter, never moved by optimizer
            self.register_buffer(
                'prefix_tokens',
                torch.arange(self.n_prefix_tokens, dtype=torch.long))
            return

        # connector always trainable (for all other non-zeroshot modes)
        for p in self.hf_model.model.mm_projector.parameters():
            p.requires_grad = True

        if mode == 'fullft':
            for p in self.hf_model.model.layers.parameters():
                p.requires_grad = True
            self.hf_model.model.embed_tokens.weight.requires_grad = True
            self.hf_model.model.norm.weight.requires_grad = True
            self.hf_model.lm_head.weight.requires_grad = True
        elif mode in ('lora', 'fedavglora'):
            targets = (_FEDAVG_LORA_TARGETS
                       if mode == 'fedavglora' else _LORA_TARGETS)
            _inject_lora(
                self.hf_model.model, r, alpha, freeze_a=False,
                target_modules=targets,
            )
            for n, p in self.hf_model.named_parameters():
                if 'lora_' in n:
                    p.requires_grad = True
        elif mode == 'ffalora':
            _inject_lora(self.hf_model.model, r, alpha, freeze_a=True)
            for n, p in self.hf_model.named_parameters():
                if 'lora_B' in n:
                    p.requires_grad = True
        elif mode == 'bitfit':
            # BitFit: connector (mm_projector, already enabled above) +
            # any bias-named params in the LLM decoder / lm_head.
            # Note: Mistral-7B uses bias=False in all Linear layers and has
            # no bias in RMSNorm, so in practice this mode trains the
            # connector only (~20 M params, ~0.27 % of 7B).
            for n, p in self.hf_model.named_parameters():
                if ('bias' in n
                        and 'mm_projector' not in n
                        and 'vision_tower' not in n):
                    p.requires_grad = True
        elif mode == 'adapter':
            # LLM-Adapters: connector (mm_projector) + bottleneck series adapters
            # after each Mistral decoder layer's MLP.
            # layer.mlp is replaced with _AdaptedMLP(original_mlp, _BottleneckAdapter).
            # Only adapter.{down,up} params are trainable; original MLP stays frozen.
            _inject_adapter(self.hf_model.model, adapter_size)
            for n, p in self.hf_model.named_parameters():
                if '.adapter.' in n:
                    p.requires_grad = True
        elif mode == 'feddat':
            # FedDAT: connector + dual adapters (global As + local Ac) per decoder layer.
            # adapter_s      (As)  : communicated — trainable
            # adapter_s_hat  (Âs)  : frozen copy of As, updated each round — NOT trainable
            # adapter_c      (Ac)  : local/personal  — trainable, never communicated
            # MKD loss uses both adapters; see _forward_loss_feddat().
            _inject_feddat(self.hf_model.model, adapter_size)
            for n, p in self.hf_model.named_parameters():
                if '.adapter_s.' in n or '.adapter_c.' in n:
                    p.requires_grad = True
        elif mode == 'surgical':
            # Surgical Fine-Tuning: connector (mm_projector, already enabled above) +
            # first surgical_n_layers decoder layers with ALL their parameters.
            # Early layers are most sensitive to input-level domain shifts
            # (different modalities / anatomy in SLAKE); frozen deeper layers preserve
            # high-level task knowledge and reduce overfitting.
            n_lay = self._surgical_n_layers
            for i, layer in enumerate(self.hf_model.model.layers):
                if i < n_lay:
                    for p in layer.parameters():
                        p.requires_grad = True
        elif mode == 'fedselect':
            # FedSelect: all LLM layers need requires_grad=True for the gradient
            # probe (fedselect_vlm._compute_layer_importance runs loss.backward()
            # over all layers to rank them by gradient L2 norm).
            # Effective parameter scope is restricted by fedselect_vlm:
            #   - _save_client_from_gpu saves ONLY selected layers + connector.
            #   - _load_client_to_gpu restores server state for non-selected layers.
            #   → client_adapters[cid] ≈ 25 % of LLM params + connector.
            for p in self.hf_model.model.layers.parameters():
                p.requires_grad = True
            self.hf_model.model.embed_tokens.weight.requires_grad = True
            self.hf_model.model.norm.weight.requires_grad = True
            self.hf_model.lm_head.weight.requires_grad = True
        else:
            raise ValueError(f'Unknown mode: {mode}')

    # ── device ───────────────────────────────────────────────────────
    @property
    def input_device(self):
        try:
            return next(self.hf_model.parameters()).device
        except StopIteration:
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── prompt / encoding (official mistral_instruct + image token) ──
    def _build_prompt(self, question: str, answer: Optional[str] = None) -> str:
        conv = conv_templates[_CONV_MODE].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
        conv.append_message(conv.roles[1], answer)
        return conv.get_prompt()

    def _encode_train(self, q: str, a: str):
        """Return (full_input_ids, labels) with the question/instruction masked."""
        q_prompt = self._build_prompt(q, answer=None)
        full_prompt = self._build_prompt(q, answer=a)
        q_ids = tokenizer_image_token(q_prompt, self.tokenizer, return_tensors='pt')
        full_ids = tokenizer_image_token(full_prompt, self.tokenizer, return_tensors='pt')
        labels = full_ids.clone()
        labels[:q_ids.shape[0]] = IGNORE_INDEX
        return full_ids, labels

    def _pad_batch(self, ids_list, labels_list):
        pad_id = self.tokenizer.pad_token_id or 0
        maxlen = max(x.shape[0] for x in ids_list)
        B = len(ids_list)
        input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((B, maxlen), dtype=torch.long)
        labels = torch.full((B, maxlen), IGNORE_INDEX, dtype=torch.long)
        for i, (ids, lab) in enumerate(zip(ids_list, labels_list)):
            L = ids.shape[0]
            input_ids[i, :L] = ids
            attn[i, :L] = 1
            labels[i, :L] = lab
        return input_ids, attn, labels

    # ── prompt-mode helpers ──────────────────────────────────────────
    def _prepare_multimodal_embeds(self, input_ids, attn, labels, img):
        """Call LLaVA's multimodal preparation to fuse image features into embeds.

        Returns (inputs_embeds, attention_mask, labels) with image patches
        inserted at the IMAGE_TOKEN_INDEX positions.
        """
        dev = self.input_device
        (_, _, new_attn, _, inputs_embeds, new_labels) = (
            self.hf_model.prepare_inputs_labels_for_multimodal(
                input_ids.to(dev), None, attn.to(dev), None,
                labels.to(dev), img.to(dev, dtype=self.hf_model.dtype),
            )
        )
        if inputs_embeds is None:
            # Fallback: no image token found (shouldn't happen in normal use)
            inputs_embeds = self.hf_model.model.embed_tokens(input_ids.to(dev))
            new_attn = attn.to(dev)
            new_labels = labels.to(dev)
        return inputs_embeds, new_attn, new_labels

    def _prepend_prompt(self, inputs_embeds, attn, labels):
        """Prepend n_prompt soft tokens; extend mask and label tensors."""
        dev = inputs_embeds.device
        B = inputs_embeds.shape[0]
        n_p = self.n_prompt
        prefix = self.prompt_embeddings.to(dev).unsqueeze(0).expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)
        prefix_mask = torch.ones(B, n_p, dtype=attn.dtype, device=dev)
        attn = torch.cat([prefix_mask, attn], dim=1)
        prefix_lbl = torch.full((B, n_p), IGNORE_INDEX, dtype=labels.dtype, device=dev)
        labels = torch.cat([prefix_lbl, labels], dim=1)
        return inputs_embeds, attn, labels

    # ── FedDAT helpers ───────────────────────────────────────────────

    def _set_feddat_mode(self, mode: str):
        """Switch all FedDAT MLP layers between 'global' and 'dat'."""
        for layer in self.hf_model.model.layers:
            if isinstance(layer.mlp, _FedDATMLP):
                layer.mlp.set_mode(mode)

    def _update_feddat_hat(self):
        """Copy adapter_s → adapter_s_hat (kept frozen).

        Called at the start of each client round after the server distributes
        the new shared adapter_s, so Âs reflects the latest global knowledge.
        """
        with torch.no_grad():
            for layer in self.hf_model.model.layers:
                if isinstance(layer.mlp, _FedDATMLP):
                    dat = layer.mlp
                    for p_s, p_hat in zip(dat.adapter_s.parameters(),
                                          dat.adapter_s_hat.parameters()):
                        p_hat.data.copy_(p_s.data.to(p_hat.device))

    @staticmethod
    def _feddat_kl_loss(student_logits: torch.Tensor,
                        teacher_logits: torch.Tensor,
                        labels:         torch.Tensor) -> torch.Tensor:
        """KL(student ‖ teacher) averaged over answer-token positions.

        Only positions where labels != IGNORE_INDEX are included
        (question / system-prompt tokens are masked out).
        """
        import torch.nn.functional as F_
        mask = (labels != IGNORE_INDEX)        # (B, T) bool
        if not mask.any():
            return student_logits.new_zeros(())
        stu = student_logits[mask].float()     # (N, V)
        tea = teacher_logits[mask].float()     # (N, V)  — teacher detached by caller
        return F_.kl_div(F_.log_softmax(stu, dim=-1),
                         F_.softmax(tea, dim=-1),
                         reduction='batchmean')

    def _forward_loss_feddat(self, images, questions, answers):
        """FedDAT two-pass MKD training loss.

        Pass 1  DAT  (Âs frozen + Ac trainable):  L_DAT = CE_DAT + β·KL(DAT‖As)
        Pass 2  Glob (As  trainable, Ac frozen ):  L_s   = CE_s   + α·KL(As‖DAT)

        Gradient routing is implicit: adapter_s has requires_grad=False during
        Pass 1, so L_DAT accumulates no gradient on adapter_s.  Likewise,
        adapter_c has requires_grad=False during Pass 2. Gradient checkpointing
        must be disabled for 'feddat' (mode-switching breaks GC recomputation).

        Image tokens are fused via _prepare_multimodal_embeds before the two
        passes so that labels_dev is aligned with the full (image-expanded)
        sequence — fixing the shape mismatch in _feddat_kl_loss.
        """
        # ── Build batch & expand image tokens once ─────────────────────
        ids_list, labels_list = [], []
        for q, a in zip(questions, answers):
            fid, lab = self._encode_train(q, str(a))
            ids_list.append(fid)
            labels_list.append(lab)
        input_ids, attn, labels = self._pad_batch(ids_list, labels_list)
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        # inputs_embeds / new_labels are image-expanded; shape [B, T_full, D] / [B, T_full]
        inputs_embeds, new_attn, new_labels = self._prepare_multimodal_embeds(
            input_ids, attn, labels, img)
        labels_dev = new_labels   # expanded labels — correct shape for KL masking

        # Eval path: single global-only forward for efficiency
        if not self.hf_model.training:
            self._set_feddat_mode('global')
            out = self.hf_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=new_attn,
                labels=labels_dev,
            )
            return out.loss

        # ── Pass 1: DAT (Âs frozen + Ac trainable, As temporarily frozen) ─
        for layer in self.hf_model.model.layers:
            if isinstance(layer.mlp, _FedDATMLP):
                for p in layer.mlp.adapter_s.parameters():
                    p.requires_grad = False
        self._set_feddat_mode('dat')
        out_dat = self.hf_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=new_attn,
            labels=labels_dev,
        )

        # ── Pass 2: Global (As trainable, Ac temporarily frozen) ──────
        for layer in self.hf_model.model.layers:
            if isinstance(layer.mlp, _FedDATMLP):
                for p in layer.mlp.adapter_s.parameters():
                    p.requires_grad = True
                for p in layer.mlp.adapter_c.parameters():
                    p.requires_grad = False
        self._set_feddat_mode('global')
        out_s = self.hf_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=new_attn,
            labels=labels_dev,
        )

        # ── Restore requires_grad for both adapters ────────────────────
        for layer in self.hf_model.model.layers:
            if isinstance(layer.mlp, _FedDATMLP):
                for p in layer.mlp.adapter_c.parameters():
                    p.requires_grad = True

        # ── MKD: bidirectional KL on answer-token positions ───────────
        kl_dat = self._feddat_kl_loss(out_dat.logits, out_s.logits.detach(),  labels_dev)
        kl_s   = self._feddat_kl_loss(out_s.logits,  out_dat.logits.detach(), labels_dev)
        L_dat  = out_dat.loss + self.dat_beta  * kl_dat   # Ac ← regularised by As
        L_s    = out_s.loss   + self.dat_alpha * kl_s     # As ← distilled from DAT

        return L_s + L_dat

    # ── FedPepTAO prefix-KV helpers ──────────────────────────────────

    def get_prompt(self, batch_size: int):
        """Compute per-layer prefix KV pairs from PrefixEncoder.

        Returns a tuple of n_layers tuples (key, value), each of shape
        (batch_size, n_kv_heads, n_prefix_tokens, head_dim).
        This matches Mistral's past_key_value format for each decoder layer.
        """
        dev = self.input_device
        prefix_tokens = self.prefix_tokens.unsqueeze(0).expand(batch_size, -1).to(dev)
        # (B, n_prefix, n_layers * 2 * n_kv_heads * head_dim)
        raw = self.prefix_encoder(prefix_tokens)
        nl = self.prefix_encoder.n_layers
        nk = self.prefix_encoder.n_kv_heads
        hd = self.prefix_encoder.head_dim
        # (B, n_prefix, n_layers*2, n_kv_heads, head_dim)
        raw = raw.view(batch_size, self.n_prefix_tokens, nl * 2, nk, hd)
        # (n_layers*2, B, n_kv_heads, n_prefix, head_dim)
        raw = raw.permute(2, 0, 3, 1, 4).contiguous()
        # n_layers tuples of (2, B, n_kv_heads, n_prefix, head_dim)
        chunks = raw.split(2)
        return tuple((c[0], c[1]) for c in chunks)

    def _forward_loss_fedpeptao(self, images, questions, answers):
        """Teacher-forcing loss with prefix KV cache (FedPepTAO training)."""
        ids_list, labels_list = [], []
        for q, a in zip(questions, answers):
            fid, lab = self._encode_train(q, str(a))
            ids_list.append(fid)
            labels_list.append(lab)
        input_ids, attn, labels = self._pad_batch(ids_list, labels_list)
        img = process_images(list(images), self.image_processor, self.hf_model.config)

        inputs_embeds, new_attn, new_labels = self._prepare_multimodal_embeds(
            input_ids, attn, labels, img)

        B = inputs_embeds.shape[0]
        dev = inputs_embeds.device
        past_key_values = self.get_prompt(B)

        # Prepend n_prefix_tokens ones to attention mask (prefix positions are visible)
        prefix_mask = torch.ones(B, self.n_prefix_tokens, dtype=new_attn.dtype, device=dev)
        extended_attn = torch.cat([prefix_mask, new_attn], dim=1)

        # use_cache=True is required: Mistral only reads past_key_values_length
        # (for correct RoPE position_ids and 4D causal mask) when use_cache=True.
        # With use_cache=False, past_key_values_length=0 → positions start at 0
        # instead of n_prefix → wrong RoPE → NaN loss. Returned cache is discarded.
        out = self.hf_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attn,
            labels=new_labels,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return out.loss

    @torch.no_grad()
    def _generate_fedpeptao(self, img, q, max_new_tokens: int):
        """Greedy autoregressive generation with prefix KV cache (per-sample)."""
        dev = self.input_device
        prompt = self._build_prompt(q, answer=None)
        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, return_tensors='pt').unsqueeze(0)
        attn = torch.ones_like(input_ids)
        labels_dummy = torch.full_like(input_ids, IGNORE_INDEX)
        image_tensor = process_images([img], self.image_processor, self.hf_model.config)

        inputs_embeds, new_attn, _ = self._prepare_multimodal_embeds(
            input_ids, attn, labels_dummy, image_tensor)

        past_key_values = self.get_prompt(1)
        prefix_mask = torch.ones(1, self.n_prefix_tokens, dtype=new_attn.dtype, device=dev)
        new_attn = torch.cat([prefix_mask, new_attn], dim=1)

        # Full forward: prefix KV || multimodal input → builds extended KV cache
        out = self.hf_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=new_attn,
            past_key_values=past_key_values,
            use_cache=True,
        )
        next_token = out.logits[:, -1, :].argmax(dim=-1)  # (1,) greedy
        generated = [next_token.item()]
        kv_cache = out.past_key_values
        new_attn = torch.cat(
            [new_attn, torch.ones(1, 1, dtype=new_attn.dtype, device=dev)], dim=1)

        # Token-by-token continuation using accumulated KV cache
        for _ in range(max_new_tokens - 1):
            if next_token.item() == self.tokenizer.eos_token_id:
                break
            out = self.hf_model(
                input_ids=next_token.unsqueeze(0),   # (1, 1)
                attention_mask=new_attn,
                past_key_values=kv_cache,
                use_cache=True,
            )
            next_token = out.logits[:, -1, :].argmax(dim=-1)
            generated.append(next_token.item())
            kv_cache = out.past_key_values
            new_attn = torch.cat(
                [new_attn, torch.ones(1, 1, dtype=new_attn.dtype, device=dev)], dim=1)

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    # ── forward (training) ───────────────────────────────────────────
    def forward_loss(self, images, questions, answers, device):
        ids_list, labels_list = [], []
        for q, a in zip(questions, answers):
            fid, lab = self._encode_train(q, str(a))
            ids_list.append(fid)
            labels_list.append(lab)
        input_ids, attn, labels = self._pad_batch(ids_list, labels_list)
        img = process_images(list(images), self.image_processor, self.hf_model.config)

        if self.mode == 'prompt':
            inputs_embeds, new_attn, new_labels = self._prepare_multimodal_embeds(
                input_ids, attn, labels, img)
            inputs_embeds, new_attn, new_labels = self._prepend_prompt(
                inputs_embeds, new_attn, new_labels)
            # Pass inputs_embeds directly; hf_model skips multimodal prep.
            out = self.hf_model(
                input_ids=None,
                attention_mask=new_attn,
                labels=new_labels,
                inputs_embeds=inputs_embeds,
            )
            return out.loss

        if self.mode == 'fedpeptao':
            return self._forward_loss_fedpeptao(images, questions, answers)

        if self.mode == 'feddat':
            return self._forward_loss_feddat(images, questions, answers)

        dev = self.input_device
        out = self.hf_model(
            input_ids=input_ids.to(dev),
            attention_mask=attn.to(dev),
            labels=labels.to(dev),
            images=img.to(dev, dtype=self.hf_model.dtype),
        )
        return out.loss

    # ── generation (evaluation) ──────────────────────────────────────
    @torch.no_grad()
    def generate_answers(self, images, questions, device, max_new_tokens: int = 32):
        self.hf_model.eval()
        dev = self.input_device
        out_texts = []

        # Zero-shot: no fine-tuning → model generates verbose explanations by default.
        # Append a concise-answer instruction so exact-match evaluation is meaningful.
        # (Trained methods already learn short answers from supervision; suffix is harmless for them.)
        if self.mode == 'zeroshot':
            questions = [q + "\nAnswer with a single word or short phrase. Do not explain."
                         for q in questions]

        if self.mode == 'fedpeptao':
            for img, q in zip(images, questions):
                out_texts.append(self._generate_fedpeptao(img, q, max_new_tokens))
            return out_texts

        if self.mode == 'prompt':
            # hf_model.generate() doesn't support inputs_embeds; use manual greedy loop
            # (same pattern as _generate_fedpeptao).
            for img, q in zip(images, questions):
                prompt = self._build_prompt(q, answer=None)
                input_ids = tokenizer_image_token(
                    prompt, self.tokenizer, return_tensors='pt').unsqueeze(0)
                attn = torch.ones_like(input_ids)
                labels_dummy = torch.full_like(input_ids, IGNORE_INDEX)
                image_tensor = process_images(
                    [img], self.image_processor, self.hf_model.config)
                inputs_embeds, new_attn, _ = self._prepare_multimodal_embeds(
                    input_ids, attn, labels_dummy, image_tensor)
                inputs_embeds, new_attn, _ = self._prepend_prompt(
                    inputs_embeds, new_attn,
                    torch.full((1, inputs_embeds.shape[1]), IGNORE_INDEX,
                               dtype=torch.long, device=inputs_embeds.device))
                # First step: full forward with inputs_embeds → get first token + KV cache
                out = self.hf_model(
                    input_ids=None,
                    inputs_embeds=inputs_embeds,
                    attention_mask=new_attn,
                    use_cache=True,
                )
                next_token = out.logits[:, -1, :].argmax(dim=-1)
                generated = [next_token.item()]
                kv_cache = out.past_key_values
                new_attn = torch.cat(
                    [new_attn, torch.ones(1, 1, dtype=new_attn.dtype,
                                         device=new_attn.device)], dim=1)
                # Continue token-by-token using KV cache
                for _ in range(max_new_tokens - 1):
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break
                    out = self.hf_model(
                        input_ids=next_token.unsqueeze(0),
                        attention_mask=new_attn,
                        past_key_values=kv_cache,
                        use_cache=True,
                    )
                    next_token = out.logits[:, -1, :].argmax(dim=-1)
                    generated.append(next_token.item())
                    kv_cache = out.past_key_values
                    new_attn = torch.cat(
                        [new_attn, torch.ones(1, 1, dtype=new_attn.dtype,
                                              device=new_attn.device)], dim=1)
                text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
                out_texts.append(text)
            return out_texts

        # FedDAT inference mode: 'global' for server_eval (A_G), 'personal' for
        # client_eval (A_P). Set via _feddat_infer_mode by the caller; default 'global'.
        if self.mode == 'feddat':
            self._set_feddat_mode(getattr(self, '_feddat_infer_mode', 'global'))

        for img, q in zip(images, questions):
            prompt = self._build_prompt(q, answer=None)
            input_ids = tokenizer_image_token(
                prompt, self.tokenizer, return_tensors='pt').unsqueeze(0).to(dev)
            image_tensor = process_images(
                [img], self.image_processor, self.hf_model.config
            ).to(dev, dtype=self.hf_model.dtype)
            output_ids = self.hf_model.generate(
                inputs=input_ids,
                images=image_tensor,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            text = self.tokenizer.batch_decode(
                output_ids, skip_special_tokens=True)[0].strip()
            out_texts.append(text)
        return out_texts

    # ── adapter state helpers ────────────────────────────────────────
    def trainable_state_dict(self):
        result = {k: v.detach().cpu()
                  for k, v in self.hf_model.named_parameters() if v.requires_grad}
        # prompt mode stores its only trainable param outside hf_model
        if self.mode == 'prompt' and hasattr(self, 'prompt_embeddings'):
            result['prompt_embeddings'] = self.prompt_embeddings.detach().cpu()
        # fedpeptao stores prefix_encoder outside hf_model
        if self.mode == 'fedpeptao' and hasattr(self, 'prefix_encoder'):
            for k, v in self.prefix_encoder.named_parameters():
                result[f'prefix_encoder.{k}'] = v.detach().cpu()
        return result

    def load_trainable_state_dict(self, state_dict):
        with torch.no_grad():
            for name, param in self.hf_model.named_parameters():
                if name in state_dict and param.requires_grad:
                    param.copy_(state_dict[name].to(param.device))
            if 'prompt_embeddings' in state_dict and hasattr(self, 'prompt_embeddings'):
                self.prompt_embeddings.data.copy_(
                    state_dict['prompt_embeddings'].to(self.prompt_embeddings.device)
                )
            if self.mode == 'fedpeptao' and hasattr(self, 'prefix_encoder'):
                for k, v in self.prefix_encoder.named_parameters():
                    key = f'prefix_encoder.{k}'
                    if key in state_dict:
                        v.data.copy_(state_dict[key].to(v.device))
            # After loading new adapter_s from server, refresh the frozen Âs copy
            if self.mode == 'feddat':
                self._update_feddat_hat()

    def lora_a_state_dict(self):
        return {k: v.detach().cpu()
                for k, v in self.hf_model.named_parameters() if 'lora_A' in k}

    def lora_b_state_dict(self):
        return {k: v.detach().cpu()
                for k, v in self.hf_model.named_parameters() if 'lora_B' in k}

    def connector_state_dict(self):
        return {k: v.detach().cpu()
                for k, v in self.hf_model.named_parameters() if 'mm_projector' in k}

    def _copy_into_params(self, sd: dict):
        params = dict(self.hf_model.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                if k in params:
                    params[k].copy_(v.to(params[k].device))

    def load_lora_state(self, lora_sd: dict):
        self._copy_into_params(lora_sd)

    def load_connector_state(self, conn_sd: dict):
        self._copy_into_params(conn_sd)

    def count_trainable_params(self):
        total = sum(p.numel() for p in self.hf_model.parameters())
        trainable = sum(p.numel() for p in self.hf_model.parameters() if p.requires_grad)
        if self.mode == 'prompt' and hasattr(self, 'prompt_embeddings'):
            total += self.prompt_embeddings.numel()
            trainable += self.prompt_embeddings.numel()
        if self.mode == 'fedpeptao' and hasattr(self, 'prefix_encoder'):
            n = sum(p.numel() for p in self.prefix_encoder.parameters())
            total += n
            trainable += n
        return trainable, total


def build_llava_med(args, device: Optional[str] = None) -> 'LLaVAMedModel':
    """Build LLaVAMedModel from an args namespace.

    fullft → device_map='auto' (shard across GPUs); device arg ignored.
    PEFT/zeroshot modes → load on CPU then move to `device`.
    """
    mode = getattr(args, 'vlm_mode', 'lora')
    model_name = getattr(args, 'model_name',
                         os.environ.get('VLM_MODEL', DEFAULT_MODEL))
    r = getattr(args, 'lora_r', 8)
    alpha = getattr(args, 'lora_alpha', 16.0)
    n_prompt = getattr(args, 'n_prompt', 16)
    n_prefix_tokens = getattr(args, 'n_prefix_tokens', 20)
    prompt_layer_list = getattr(args, 'prompt_layer_list', None)
    adapter_size = getattr(args, 'adapter_size', 64)
    dat_alpha = getattr(args, 'dat_alpha', 0.5)
    dat_beta  = getattr(args, 'dat_beta',  0.5)
    surgical_n_layers = getattr(args, 'surgical_n_layers', 8)
    # LLaVA-Med v1.5 weights are bf16-native; bf16 is more numerically stable
    # than fp16 for LoRA/connector training and is supported on A100/H100.
    dtype = torch.bfloat16 if getattr(args, 'fp16', True) else torch.float32
    gc = getattr(args, 'gradient_checkpointing', True)

    # fullft runs on a single 80GB GPU with 8-bit Adam (device_map sharding for
    # training is unreliable here; 8-bit Adam keeps weights+grads+optimizer < 80GB).
    device_map = None

    model = LLaVAMedModel(
        model_name=model_name, mode=mode,
        lora_r=r, lora_alpha=alpha,
        n_prompt=n_prompt,
        n_prefix_tokens=n_prefix_tokens,
        prompt_layer_list=prompt_layer_list,
        adapter_size=adapter_size,
        dat_alpha=dat_alpha, dat_beta=dat_beta,
        surgical_n_layers=surgical_n_layers,
        torch_dtype=dtype, device_map=device_map,
        gradient_checkpointing=gc,
    )

    if device is not None:
        model.hf_model.to(device)
        if mode == 'prompt' and hasattr(model, 'prompt_embeddings'):
            model.prompt_embeddings.data = model.prompt_embeddings.data.to(device)
        if mode == 'fedpeptao' and hasattr(model, 'prefix_encoder'):
            model.prefix_encoder.to(device)
            model.prefix_tokens = model.prefix_tokens.to(device)

    return model
