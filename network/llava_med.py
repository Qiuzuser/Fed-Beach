"""
LLaVA-Med v1.5 (Mistral-7B) wrapper for federated VLM experiments.

Uses the OFFICIAL llava package (github.com/microsoft/LLaVA-Med) model class
`LlavaMistralForCausalLM`, loaded fully offline:
  - The CLIP vision-tower weights are extracted from the checkpoint into a local
    dir and `config.mm_vision_tower` is repointed there,
    so NO hub download happens on the compute node.

Trainable scope:
  - connector : model.model.mm_projector  (mlp2x_gelu: Linear-GELU-Linear)
  - LLM       : method-specific LoRA projections or full parameters [fullft]
Full FT additionally trains the CLIP vision tower; PEFT modes keep it frozen.
CLIP here is the vision encoder only, not a separate CLIP text encoder.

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
from types import MethodType
from typing import Optional

from transformers import AutoTokenizer, AutoConfig

# Importing the llava model registers `llava_mistral` with AutoConfig/AutoModel.
from llava.model import LlavaMistralForCausalLM            # noqa: F401
from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, process_images

DEFAULT_MODEL = '/data/zlh/models/llava-med-v1.5-mistral-7b'
LOCAL_CLIP    = os.environ.get('VLM_CLIP_MODEL', '/data/zlh/models/clip-vit-large-patch14-336')
_FEDAVG_LORA_TARGETS = (
    'q_proj', 'k_proj', 'v_proj', 'o_proj',
    'gate_proj', 'up_proj', 'down_proj',
)
_CONV_MODE    = 'mistral_instruct'
VLM_MODES = frozenset({'fullft', 'fedavglora', 'fedsalora', 'pego',
                       'prompt', 'fedpgp', 'trip', 'feddat', 'c2a', 'fedsdaf',
                       'selective', 'subflot', 'spider'})


def _trainable_clip_forward(tower, images):
    """LLaVA CLIP feature selection without its hard-coded @no_grad wrapper.

    Bound only on a full-FT model instance, retaining all parameter names.
    Respect the caller's grad context so evaluation still uses no_grad.
    """
    def encode(batch):
        output = tower.vision_tower(
            batch.to(device=tower.device, dtype=tower.dtype),
            output_hidden_states=True,
        )
        return tower.feature_select(output).to(batch.dtype)

    if isinstance(images, list):
        return [encode(image.unsqueeze(0)) for image in images]
    return encode(images)


# ─────────────────── FedDAT Dual-Adapter MLP ────────────────────────

from network.feddat_vlm import _FedDATMLP, _inject_feddat


# ─────────────────────── LoRA for Mistral-7B ───────────────────────

class _LoRALinear(nn.Module):
    """LoRA applied to a single nn.Linear. Base weight frozen."""

    def __init__(self, linear: nn.Linear, r: int, alpha: float,
                 dropout: float = 0.0, rank_stabilized: bool = False):
        super().__init__()
        if r < 1 or not 0 <= dropout < 1:
            raise ValueError('LoRA requires positive rank and dropout in [0, 1)')
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / (r ** 0.5 if rank_stabilized else r)
        self.lora_dropout = nn.Dropout(dropout)
        # LoRA params must match the base linear's dtype/device (bf16/fp16),
        # otherwise the matmul x @ A^T @ B^T raises a dtype mismatch.
        dt = self.linear.weight.dtype
        dev = self.linear.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(r, linear.in_features, dtype=dt, device=dev))
        self.lora_B = nn.Parameter(
            torch.zeros(linear.out_features, r, dtype=dt, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=(5 ** 0.5))

    def forward(self, x):
        return self.linear(x) + (self.lora_dropout(x) @ self.lora_A.t()
                                 @ self.lora_B.t()) * self.scale


def _inject_lora(mistral_model, r: int, alpha: float,
                 target_modules=_FEDAVG_LORA_TARGETS, dropout: float = 0.0,
                 rank_stabilized: bool = False):
    """Replace selected attention and MLP projections with LoRA variants."""
    for layer_idx, layer in enumerate(mistral_model.layers):
        found = set()
        for module in (layer.self_attn, layer.mlp):
            for mod_name in target_modules:
                if not hasattr(module, mod_name):
                    continue
                orig = getattr(module, mod_name)
                found.add(mod_name)
                if isinstance(orig, _LoRALinear):
                    continue
                if not isinstance(orig, nn.Linear):
                    raise TypeError(f'Layer {layer_idx}.{mod_name} must be nn.Linear')
                setattr(module, mod_name, _LoRALinear(
                    orig, r, alpha, dropout=dropout, rank_stabilized=rank_stabilized))
        if found != set(target_modules):
            raise ValueError(f'Layer {layer_idx} missing LoRA targets: '
                             f'{sorted(set(target_modules) - found)}')
    return mistral_model


# ─────────────────────── Model wrapper ───────────────────────

class LLaVAMedModel(nn.Module):
    """Thin wrapper around the official LlavaMistralForCausalLM.

    mode:
      'fullft'     – full CLIP vision encoder + connector + full LLM trainable
      'fedavglora' – connector + LoRA A/B on attention Q/K/V/O and MLP gate/up/down
      'fedsalora'  – same seven targets; shared A/connector, private B (FedSA recipe)
      'pego'      – connector + N groups of rank-r LoRA on all seven projections
      'feddat'    – connector + dual adapters (global As + local Ac) with MKD (FedDAT)
      'c2a'      – connector + shared context-conditioned hypernetwork after every FFN
      'fedsdaf'  – connector + shared invariant/private aware adapters after every FFN
      'selective' – connector + dynamically selected original Mistral decoder blocks
      'subflot'   – connector + personalized original attention/MLP module selection
      'spider'    – connector + last decoder blocks, SPIDER elementwise allocation
      'prompt'    – soft prefix-prompt embeddings only (PromptFL)
      'fedpgp'    – shared + private low-rank input soft prompt, frozen backbone
      'trip'      – input prompt experts with frozen token router and backbone
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, mode: str = 'fedavglora',
                 lora_r: Optional[int] = None, lora_alpha: Optional[float] = None,
                 lora_dropout: Optional[float] = None,
                 pego_groups: int = 4,
                 n_prompt: int = 16,
                 fedpgp_rank: int = 4,
                 trip_options: Optional[dict] = None,
                 adapter_size: Optional[int] = None,
                 dat_alpha: float = 1.,
                 dat_beta: float = 1.,
                 dat_reduction_factor: int = 16,
                 c2a_options: Optional[dict] = None,
                 spider_layers: int = 2,
                 torch_dtype=torch.bfloat16, device_map: Optional[str] = None,
                 gradient_checkpointing: bool = True):
        super().__init__()
        if mode not in VLM_MODES:
            raise ValueError(f'Unsupported VLM mode: {mode}; supported: {sorted(VLM_MODES)}')
        self.spider_layers = spider_layers
        if lora_r is None:
            lora_r = {'fedavglora': 16, 'pego': 4}.get(mode, 8)
        if lora_alpha is None:
            lora_alpha = {'fedavglora': 1.0, 'pego': float(lora_r)}.get(mode, 16.0)
        if lora_dropout is None:
            lora_dropout = {'fedavglora': 0.25, 'fedsalora': 0.05}.get(mode, 0.0)
        self.lora_dropout = lora_dropout
        self.pego_groups = pego_groups
        if mode == 'pego' and (lora_alpha != lora_r or lora_dropout != 0):
            raise ValueError('PEGO uses unit scaling and no LoRA dropout')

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

        # Load CLIP. _apply_mode below determines whether it stays frozen.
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
        # FedDAT finishes each phase's backward before switching its branch,
        # so activation checkpointing is safe for the alternating trainer.
        if gradient_checkpointing:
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
        self.fedpgp_rank = fedpgp_rank
        self.trip_options = trip_options or {}
        self.c2a_options = c2a_options or {}
        if adapter_size is None:
            if mode == 'feddat':
                if dat_reduction_factor < 1 or config.hidden_size // dat_reduction_factor < 1:
                    raise ValueError('Invalid FedDAT adapter reduction factor')
                adapter_size = config.hidden_size // dat_reduction_factor
            elif mode == 'fedsdaf':
                adapter_size = config.hidden_size // 4
            else:
                adapter_size = 16 if mode == 'c2a' else 64
        self.adapter_size = adapter_size
        self.dat_alpha    = dat_alpha
        self.dat_beta     = dat_beta
        self._apply_mode(mode, lora_r, lora_alpha, adapter_size)
        if gradient_checkpointing and mode == 'fullft':
            vision_tower.vision_tower.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

    # ── trainable-parameter selection ───────────────────────────────
    def _apply_mode(self, mode: str, r: int, alpha: float, adapter_size: int = 64):
        if mode not in VLM_MODES:
            raise ValueError(f'Unsupported VLM mode: {mode}')
        for p in self.hf_model.parameters():
            p.requires_grad = False

        if mode == 'trip':
            from network.trip_vlm import TRIPInputPrompts
            vision_dim = self.hf_model.get_vision_tower().config.hidden_size
            self.trip_prompt = TRIPInputPrompts(
                self.n_prompt, self.hf_model.config.hidden_size, vision_dim,
                **getattr(self, 'trip_options', {})).to(self.input_device)
            return  # Frozen CLIP, projector, and every original LLM parameter.

        if mode == 'fedpgp':
            from network.fedpgp_vlm import FedPGPInputPrompt
            self.fedpgp_prompt = FedPGPInputPrompt(
                self.n_prompt, self.hf_model.config.hidden_size,
                getattr(self, 'fedpgp_rank', 4), next(self.hf_model.parameters()).device)
            self._fedpgp_global = False
            return  # Projector is intentionally frozen under the input-only scope.

        if mode == 'prompt':
            # PromptFL: learnable prefix-prompt embeddings only.
            # All hf_model weights stay frozen; only n_prompt soft tokens are trained.
            hidden_size = self.hf_model.config.hidden_size
            dev = next(self.hf_model.parameters()).device
            if self.n_prompt < 1:
                raise ValueError('PromptFL needs a positive soft-token count')
            # Official PromptFL: zero-mean Normal(0.02), generic context.
            # FP32 master prompt prevents small SGD/warmup updates from rounding
            # away in BF16; cast only its differentiable forward view below.
            init = torch.empty(self.n_prompt, hidden_size, dtype=torch.float32, device=dev)
            nn.init.normal_(init, mean=0., std=0.02)
            self.prompt_embeddings = nn.Parameter(init)
            return

        # Non-prompt methods train the full connector.
        for p in self.hf_model.model.mm_projector.parameters():
            p.requires_grad = True

        if mode == 'fullft':
            self.hf_model.requires_grad_(True)
            tower = self.hf_model.get_vision_tower()
            # Merely unfreezing the weights is insufficient: the upstream
            # CLIPVisionTower.forward is decorated with torch.no_grad().
            tower.forward = MethodType(_trainable_clip_forward, tower)
        elif mode == 'spider':
            from network.spider_vlm import select_last_blocks
            select_last_blocks(self, getattr(self, 'spider_layers', 2))
        elif mode == 'subflot':
            from network.subflot_vlm import select_units
            select_units(self, [])
        elif mode == 'selective':
            # Dynamic selection is coordinated by selectivelayer_vlm before each
            # local epoch. Start with projector only to avoid per-client copies
            # of all candidate block weights in the generic base constructor.
            from network.selective_vlm import select_blocks
            select_blocks(self, [])
        elif mode == 'pego':
            from network.pego_vlm import inject_mistral_pego
            inject_mistral_pego(self.hf_model.model, r, getattr(self, 'pego_groups', 4))
        elif mode in ('fedavglora', 'fedsalora'):
            dropout = getattr(self, 'lora_dropout', 0.25 if mode == 'fedavglora' else 0.05)
            _inject_lora(
                self.hf_model.model, r, alpha,
                target_modules=_FEDAVG_LORA_TARGETS,
                dropout=dropout,
                rank_stabilized=(mode == 'fedavglora'),
            )
            for n, p in self.hf_model.named_parameters():
                if 'lora_' in n:
                    p.requires_grad = True
        elif mode == 'c2a':
            from network.c2a_vlm import inject_c2a
            inject_c2a(self.hf_model.model, rank=adapter_size,
                       **getattr(self, 'c2a_options', {}))
        elif mode == 'fedsdaf':
            from network.fedsdaf_vlm import inject_fedsdaf
            inject_fedsdaf(self.hf_model.model, adapter_size)
        elif mode == 'feddat':
            # FedDAT: connector + dual adapters (global As + local Ac) per decoder layer.
            # adapter_s      (As)  : communicated — trainable
            # adapter_s_hat  (Âs)  : frozen copy of As, updated each round — NOT trainable
            # adapter_c      (Ac)  : local/personal  — trainable, never communicated
            # MKD uses sequential updates in alg/feddat_vlm.py.
            _inject_feddat(self.hf_model.model, adapter_size)
            for n, p in self.hf_model.named_parameters():
                if '.adapter_s.' in n or '.adapter_c.' in n:
                    p.requires_grad = True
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

    def set_prompt_training_mode(self):
        """Deterministic frozen backbone with a live prompt gradient path."""
        self.hf_model.eval()
        decoder = self.hf_model.model
        # Transformers gates checkpoint dispatch on MistralModel.training.
        # Enable only that dispatcher; decoder layers/attention/vision remain
        # eval, including functional attention dropout. No no_grad on the LLM.
        if getattr(decoder, 'gradient_checkpointing', False):
            decoder.training = True

    def _prepend_prompt(self, inputs_embeds, attn, labels):
        """Prepend n_prompt soft tokens; extend mask and label tensors."""
        dev = inputs_embeds.device
        B = inputs_embeds.shape[0]
        n_p = self.n_prompt
        prefix = self.prompt_embeddings.to(device=dev, dtype=inputs_embeds.dtype)
        prefix = prefix.unsqueeze(0).expand(B, -1, -1)
        inputs_embeds = torch.cat([prefix, inputs_embeds], dim=1)
        prefix_mask = torch.ones(B, n_p, dtype=attn.dtype, device=dev)
        attn = torch.cat([prefix_mask, attn], dim=1)
        prefix_lbl = torch.full((B, n_p), IGNORE_INDEX, dtype=labels.dtype, device=dev)
        labels = torch.cat([prefix_lbl, labels], dim=1)
        return inputs_embeds, attn, labels

    def _insert_fedpgp(self, input_ids, original_mask, prepared, global_only=None):
        from network.fedpgp_vlm import insert_after_image
        if global_only is None:
            global_only = self._fedpgp_global
        return insert_after_image(self.fedpgp_prompt(global_only), input_ids, original_mask,
                                  *prepared, image_token=IMAGE_TOKEN_INDEX)

    def forward_fedpgp_objective(self, images, questions, answers, device, mu=1., temperature=.5):
        from network.fedpgp_vlm import fedpgp_vqa_objective
        pairs = [self._encode_train(q, str(a)) for q, a in zip(questions, answers)]
        input_ids, mask, labels = self._pad_batch(*zip(*pairs))
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        base = self._prepare_multimodal_embeds(input_ids, mask, labels, img)
        personal = self._insert_fedpgp(input_ids, mask, base, global_only=False)
        shared = self._insert_fedpgp(input_ids, mask, base, global_only=True)
        return fedpgp_vqa_objective(self.hf_model, personal, shared, base, mu, temperature)

    def _prepare_trip(self, input_ids, mask, labels, images, training=None):
        """Reuse the same frozen vision pass for LLaVA inputs and TRIP routing.

        Route on final CLIP encoder tokens including CLS, before its final
        pooling norm/projection. The projector still receives LLaVA's original
        selected patch features (normally penultimate block, no CLS).
        """
        from network.fedpgp_vlm import insert_after_image
        tokens = []
        tower = self.hf_model.get_vision_tower().vision_tower
        handle = tower.register_forward_hook(
            lambda module, args, output: tokens.append(output.last_hidden_state.detach()))
        try:
            with torch.no_grad():
                base = self._prepare_multimodal_embeds(input_ids, mask, labels, images)
                base = tuple(t.detach() for t in base)
        finally:
            handle.remove()
        if not tokens or sum(len(t) for t in tokens) != len(input_ids):
            raise ValueError('TRIP requires one frozen CLIP image sequence per VQA example')
        context, weights = self.trip_prompt(torch.cat(tokens), training)
        prompted = insert_after_image(context, input_ids, mask, *base, image_token=IMAGE_TOKEN_INDEX)
        return prompted, base, weights

    def forward_trip_objective(self, images, questions, answers, device,
                               coefficient=1., chunk_tokens=128):
        from network.trip_vlm import trip_vqa_objective
        pairs = [self._encode_train(q, str(a)) for q, a in zip(questions, answers)]
        input_ids, mask, labels = self._pad_batch(*zip(*pairs))
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        prompted, base, _ = self._prepare_trip(input_ids, mask, labels, img, training=True)
        return trip_vqa_objective(self.hf_model, prompted, base, coefficient, chunk_tokens)

    # ── C2A helpers ─────────────────────────────────────────────────

    def _forward_loss_c2a(self, images, questions, answers):
        from network.c2a_vlm import prefix_mask
        from network.feddat_vlm import answer_logits
        pairs = [self._encode_train(q, str(a)) for q, a in zip(questions, answers)]
        ids, mask, labels = self._pad_batch(*zip(*pairs))
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        prepared = self._prepare_multimodal_embeds(ids, mask, labels, img)
        # This context must survive until backward completes: checkpointed
        # FFNs recompute their hypernetwork during activation recomputation.
        self.hf_model.model.c2a_hypernet.set_context(prefix_mask(prepared[1], prepared[2]))
        logits, targets = answer_logits(self.hf_model, prepared)
        return torch.nn.functional.cross_entropy(logits.float(), targets)

    def _generate_c2a(self, images, questions, max_new_tokens):
        from network.c2a_vlm import generate_c2a
        if not questions or max_new_tokens <= 0:
            return [''] * len(questions)
        ids = [tokenizer_image_token(self._build_prompt(q, answer=None), self.tokenizer,
                                     return_tensors='pt') for q in questions]
        ids, mask, labels = self._pad_batch(ids, [torch.full_like(row, IGNORE_INDEX) for row in ids])
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        prepared = self._prepare_multimodal_embeds(ids, mask, labels, img)
        return generate_c2a(self.hf_model, self.tokenizer, prepared, max_new_tokens)

    # ── FedSDAF helpers ──────────────────────────────────────────────

    def _forward_loss_fedsdaf(self, images, questions, answers):
        from network.fedsdaf_vlm import set_phase
        set_phase(self.hf_model.model, getattr(self, '_sdaf_infer_mode', 'global'))
        logits, targets = self.forward_feddat_logits(self.prepare_feddat_batch(images, questions, answers))
        return torch.nn.functional.cross_entropy(logits.float(), targets)

    def load_fedsdaf_state(self, state, global_only=False):
        from network.fedsdaf_vlm import is_shared, is_private
        parameters = {n: p for n, p in self.hf_model.named_parameters()
                      if is_shared(n) or (not global_only and is_private(n))}
        if (not isinstance(state, dict) or state.keys() != parameters.keys()
                or any(state[n].shape != p.shape for n, p in parameters.items())):
            raise ValueError('Incompatible FedSDAF shared/private parameter state')
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(state[name].to(p.device))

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

    def set_feddat_phase(self, phase):
        self._set_feddat_mode(phase)
        for layer in self.hf_model.model.layers:
            layer.mlp.adapter_s.requires_grad_(phase == 'global')
            layer.mlp.adapter_c.requires_grad_(phase == 'dat')
            layer.mlp.adapter_s_hat.requires_grad_(False)

    def restore_feddat_trainability(self):
        for layer in self.hf_model.model.layers:
            layer.mlp.adapter_s.requires_grad_(True)
            layer.mlp.adapter_c.requires_grad_(True)
            layer.mlp.adapter_s_hat.requires_grad_(False)
        self._set_feddat_mode('global')

    def prepare_feddat_batch(self, images, questions, answers):
        pairs = [self._encode_train(q, str(a)) for q, a in zip(questions, answers)]
        ids, mask, labels = self._pad_batch(*zip(*pairs))
        img = process_images(list(images), self.image_processor, self.hf_model.config)
        return ids, mask, labels, img

    def forward_feddat_logits(self, batch):
        from network.feddat_vlm import answer_logits
        # Rebuild after each optimizer update: projector is trainable in both
        # phases, so its previous autograd graph/embeddings cannot be reused.
        prepared = self._prepare_multimodal_embeds(*batch)
        return answer_logits(self.hf_model, prepared)

    def _forward_loss_feddat(self, images, questions, answers):
        # Validation uses CE for the requested G/P branch, never the MKD loss.
        import torch.nn.functional as F
        self._set_feddat_mode(getattr(self, '_feddat_infer_mode', 'global'))
        logits, targets = self.forward_feddat_logits(self.prepare_feddat_batch(images, questions, answers))
        return F.cross_entropy(logits.float(), targets)

    def feddat_frozen_state_dict(self):
        return {n: p.detach().to(device='cpu', copy=True) for n, p in self.hf_model.named_parameters()
                if '.adapter_s_hat.' in n}

    def load_feddat_frozen_state_dict(self, state):
        parameters = {n: p for n, p in self.hf_model.named_parameters() if '.adapter_s_hat.' in n}
        self._copy_feddat_state(parameters, state)

    @staticmethod
    def _copy_feddat_state(parameters, state):
        if set(state) != set(parameters) or any(state[n].shape != p.shape for n, p in parameters.items()):
            raise ValueError('Incompatible FedDAT shared/private/frozen parameter state')
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(state[name].to(parameter.device))

    def _load_feddat_state(self, state, global_only=False):
        parameters = {n: p for n, p in self.hf_model.named_parameters()
                      if 'mm_projector' in n or '.adapter_s.' in n
                      or (not global_only and '.adapter_c.' in n)}
        self._copy_feddat_state(parameters, state)
        # Frozen hats are refreshed only at local-round start, never on eval/load.

    # ── forward (training) ───────────────────────────────────────────
    def forward_loss(self, images, questions, answers, device):
        if self.mode == 'c2a':
            return self._forward_loss_c2a(images, questions, answers)
        if self.mode == 'fedsdaf':
            return self._forward_loss_fedsdaf(images, questions, answers)
        ids_list, labels_list = [], []
        for q, a in zip(questions, answers):
            fid, lab = self._encode_train(q, str(a))
            ids_list.append(fid)
            labels_list.append(lab)
        input_ids, attn, labels = self._pad_batch(ids_list, labels_list)
        img = process_images(list(images), self.image_processor, self.hf_model.config)

        if self.mode in ('prompt', 'fedpgp', 'trip'):
            if self.mode == 'trip':
                prepared, _, _ = self._prepare_trip(input_ids, attn, labels, img)
                inputs_embeds, new_attn, new_labels = prepared
            else:
                inputs_embeds, new_attn, new_labels = self._prepare_multimodal_embeds(
                    input_ids, attn, labels, img)
            if self.mode == 'fedpgp':
                inputs_embeds, new_attn, new_labels = self._insert_fedpgp(
                    input_ids, attn, (inputs_embeds, new_attn, new_labels))
            elif self.mode == 'prompt':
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
        if self.mode == 'c2a':
            return self._generate_c2a(images, questions, max_new_tokens)
        dev = self.input_device
        out_texts = []

        if self.mode in ('prompt', 'fedpgp', 'trip'):
            # hf_model.generate() doesn't support inputs_embeds; use manual greedy loop
            if max_new_tokens <= 0:
                return [''] * len(questions)
            for img, q in zip(images, questions):
                prompt = self._build_prompt(q, answer=None)
                input_ids = tokenizer_image_token(
                    prompt, self.tokenizer, return_tensors='pt').unsqueeze(0)
                attn = torch.ones_like(input_ids)
                labels_dummy = torch.full_like(input_ids, IGNORE_INDEX)
                image_tensor = process_images(
                    [img], self.image_processor, self.hf_model.config)
                if self.mode == 'trip':
                    prepared, _, _ = self._prepare_trip(
                        input_ids, attn, labels_dummy, image_tensor, training=False)
                    inputs_embeds, new_attn, _ = prepared
                else:
                    inputs_embeds, new_attn, _ = self._prepare_multimodal_embeds(
                        input_ids, attn, labels_dummy, image_tensor)
                labels = torch.full(inputs_embeds.shape[:2], IGNORE_INDEX,
                                    dtype=torch.long, device=inputs_embeds.device)
                if self.mode == 'fedpgp':
                    inputs_embeds, new_attn, _ = self._insert_fedpgp(
                        input_ids, attn, (inputs_embeds, new_attn, labels))
                elif self.mode == 'prompt':
                    inputs_embeds, new_attn, _ = self._prepend_prompt(inputs_embeds, new_attn, labels)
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
        if self.mode == 'fedsdaf':
            from network.fedsdaf_vlm import set_phase
            set_phase(self.hf_model.model, getattr(self, '_sdaf_infer_mode', 'global'))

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
        result = {k: v.detach().to(device='cpu', copy=True)
                  for k, v in self.hf_model.named_parameters() if v.requires_grad}
        # prompt mode stores its only trainable param outside hf_model
        if self.mode == 'prompt' and hasattr(self, 'prompt_embeddings'):
            result['prompt_embeddings'] = self.prompt_embeddings.detach().to(device='cpu', copy=True)
        if self.mode == 'fedpgp':
            result.update({f'fedpgp_prompt.{k}': p.detach().to(device='cpu', copy=True)
                           for k, p in self.fedpgp_prompt.named_parameters()})
        if self.mode == 'trip':
            result['trip_prompt.experts'] = self.trip_prompt.experts.detach().to(device='cpu', copy=True)
        return result

    def load_trainable_state_dict(self, state_dict):
        if self.mode == 'spider':
            from network.selective_vlm import load_candidate_state
            load_candidate_state(self, state_dict, full=False)
            return
        if self.mode == 'subflot':
            from network.subflot_vlm import load_state
            load_state(self, state_dict, full=False)
            return
        if self.mode == 'selective':
            from network.selective_vlm import load_candidate_state
            load_candidate_state(self, state_dict, full=False)
            return
        if self.mode == 'fedsdaf':
            self.load_fedsdaf_state(state_dict)
            return
        if self.mode == 'c2a':
            self.hf_model.model.c2a_hypernet.clear_context()
        if self.mode == 'feddat':
            self._load_feddat_state(state_dict, global_only=False)
            return
        if self.mode == 'trip':
            if set(state_dict) != {'trip_prompt.experts'}:
                raise ValueError('TRIP trainable state must contain only the input prompt expert bank')
            value = state_dict['trip_prompt.experts']
            if value.shape != self.trip_prompt.experts.shape:
                raise ValueError('TRIP expert count/token length/hidden size mismatch')
            with torch.no_grad():
                self.trip_prompt.experts.copy_(value.to(self.trip_prompt.experts.device))
            return
        if self.mode == 'fedpgp':
            self._load_fedpgp_state(state_dict, global_only=False)
            return
        if self.mode == 'prompt':
            if set(state_dict) != {'prompt_embeddings'}:
                raise ValueError('PromptFL state must contain only prompt_embeddings')
            if state_dict['prompt_embeddings'].shape != self.prompt_embeddings.shape:
                raise ValueError('PromptFL prompt shape mismatch')
        if self.mode in ('fullft', 'fedavglora', 'fedsalora', 'pego', 'c2a'):
            expected = {name: p for name, p in self.hf_model.named_parameters()
                        if p.requires_grad}
            missing = expected.keys() - state_dict.keys()
            unexpected = state_dict.keys() - expected.keys()
            if missing or unexpected:
                scope = ('CLIP vision + projector + LLM' if self.mode == 'fullft'
                         else 'shared C2A hypernetwork + projector' if self.mode == 'c2a'
                         else 'all Mistral LoRA A/B + projector')
                raise ValueError(
                    f'{self.mode} state must include {scope}; '
                    f'missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}')
            for name, param in expected.items():
                if param.shape != state_dict[name].shape:
                    raise ValueError(f'{self.mode} state shape mismatch: {name}')
        with torch.no_grad():
            for name, param in self.hf_model.named_parameters():
                if name in state_dict and param.requires_grad:
                    param.copy_(state_dict[name].to(param.device))
            if 'prompt_embeddings' in state_dict and hasattr(self, 'prompt_embeddings'):
                self.prompt_embeddings.data.copy_(
                    state_dict['prompt_embeddings'].to(self.prompt_embeddings.device)
                )

    def _load_fedpgp_state(self, state, global_only=False):
        parameters = {f'fedpgp_prompt.{k}': p for k, p in self.fedpgp_prompt.named_parameters()
                      if not global_only or k == 'sigma'}
        if state.keys() != parameters.keys():
            raise ValueError('FedPGP global state needs sigma only; client state needs sigma/U/V')
        for key, parameter in parameters.items():
            if state[key].shape != parameter.shape:
                raise ValueError(f'FedPGP prompt shape mismatch: {key}')
        with torch.no_grad():
            for key, parameter in parameters.items():
                parameter.copy_(state[key].to(parameter.device))
        self._fedpgp_global = global_only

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
        if self.mode == 'fedpgp':
            n = sum(p.numel() for p in self.fedpgp_prompt.parameters())
            total += n
            trainable += n
        if self.mode == 'trip':
            n = self.trip_prompt.experts.numel()
            total += n
            trainable += n
        return trainable, total


def build_llava_med(args, device: Optional[str] = None) -> 'LLaVAMedModel':
    """Build LLaVAMedModel from an args namespace.

    Load on CPU then move to `device`. Full FT uses one model and serial
    clients; no inference-only device_map/offloading is used for training.
    """
    mode = getattr(args, 'vlm_mode', 'fedavglora')
    model_name = getattr(args, 'model_name',
                         os.environ.get('VLM_MODEL', DEFAULT_MODEL))
    r = getattr(args, 'lora_r', None)
    alpha = getattr(args, 'lora_alpha', None)
    n_prompt = getattr(args, 'n_prompt', 16)
    adapter_size = getattr(args, 'adapter_size', None)
    dat_alpha = getattr(args, 'dat_alpha', 1.)
    dat_beta  = getattr(args, 'dat_beta', 1.)
    # LLaVA-Med v1.5 weights are bf16-native; bf16 is more numerically stable
    # than fp16 for LoRA/connector training and is supported on A100/H100.
    dtype = torch.bfloat16 if getattr(args, 'fp16', True) else torch.float32
    gc = getattr(args, 'gradient_checkpointing', True)

    # Full FT uses ordinary AdamW. Actual memory depends on batch/sequence
    # length; do not promise that a given GPU capacity is sufficient.
    device_map = None

    model = LLaVAMedModel(
        model_name=model_name, mode=mode,
        spider_layers=getattr(args, 'spider_layers', 2),
        lora_r=r, lora_alpha=alpha,
        lora_dropout=getattr(args, 'lora_dropout', None),
        pego_groups=getattr(args, 'pego_groups', 4),
        n_prompt=n_prompt,
        fedpgp_rank=getattr(args, 'fedpgp_rank', 4),
        trip_options=dict(experts=getattr(args, 'trip_experts', 4),
                          capacity_train=getattr(args, 'trip_capacity_train', 1.),
                          capacity_infer=getattr(args, 'trip_capacity_infer', 2.),
                          seed=getattr(args, 'seed', 0),
                          cluster_iters=getattr(args, 'trip_cluster_iters', 100),
                          cache_size=getattr(args, 'trip_cache_size', 4096)),
        adapter_size=adapter_size,
        dat_alpha=dat_alpha, dat_beta=dat_beta,
        dat_reduction_factor=getattr(args, 'dat_reduction_factor', 16),
        c2a_options=dict(task_dim=getattr(args, 'c2a_task_dim', 8),
                         con_dim=getattr(args, 'c2a_con_dim', 32)),
        torch_dtype=dtype, device_map=device_map,
        gradient_checkpointing=gc,
    )

    if device is not None:
        model.hf_model.to(device)
        if mode == 'prompt' and hasattr(model, 'prompt_embeddings'):
            model.prompt_embeddings.data = model.prompt_embeddings.data.to(device)
        if mode == 'fedpgp':
            model.fedpgp_prompt.to(device)
        if mode == 'trip':
            model.trip_prompt.to(device)

    return model
