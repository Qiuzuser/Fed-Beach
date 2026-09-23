"""FedPepTAO for VLM (LLaVA-Med).

Adaptation of FedPepTAO (Li et al., NeurIPS 2023) to generative medical VQA:
  - Foundation model (LLaVA-Med) is fully frozen.
  - Learnable prefix KV cache for all Mistral decoder layers (P-tuning V2 style).
    PrefixEncoder: Embedding(n_prefix, n_layers × 2 × n_kv_heads × head_dim)
    Mistral-7B GQA params: n_kv_heads=8, head_dim=128, n_layers=32
    → 20 × (32 × 2 × 8 × 128) = 20 × 65536 ≈ 1.31M trainable params
  - FedAvg aggregates prefix params for prompt_layer_list layers (global/transferable).
  - Layers NOT in prompt_layer_list are kept local (personalization).
    Default: prompt_layer_list = all 32 layers (no personalization, pure FedAvg).

Communication cost per round:
  Full adapter (all 32 layers): 20 × 65536 × 2 bytes (bf16) ≈ 2.56 MB
  vs. LoRA r=8: ~74 MB

Reference: Li et al., "FedPepTAO: Federated Personalization Prefix Tuning
           with Asynchronous and Overlap Updates", NeurIPS 2023.
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


def _merge_adapters(local_sd: dict, global_sd: dict, prompt_layer_list: list,
                    n_prefix: int, n_layers: int, n_kv_heads: int, head_dim: int):
    """Merge global prefix params (prompt_layer_list) into local adapter.

    For layers in prompt_layer_list: overwrite with global (server) values.
    For other layers: keep local values unchanged.

    Args:
        local_sd:  state dict from client (all layers, local)
        global_sd: aggregated server state dict (all layers, global)
        prompt_layer_list: layer indices that are globally communicated
        n_prefix, n_layers, n_kv_heads, head_dim: prefix encoder architecture

    Returns:
        Merged state dict for the client.
    """
    merged = copy.deepcopy(local_sd)
    key = 'prefix_encoder.embedding.weight'
    if key not in local_sd or key not in global_sd:
        return merged

    # (n_prefix, n_layers * 2 * n_kv_heads * head_dim) → (n_prefix, n_layers, 2, kv_dim)
    kv_dim = n_kv_heads * head_dim
    local_w = local_sd[key].view(n_prefix, n_layers, 2, kv_dim).clone()
    global_w = global_sd[key].view(n_prefix, n_layers, 2, kv_dim)

    # Overwrite transferable layers with global aggregation
    local_w[:, prompt_layer_list, :, :] = global_w[:, prompt_layer_list, :, :]

    merged[key] = local_w.view(n_prefix, n_layers * 2 * kv_dim)
    return merged


class fedpeptao_vlm(FedVLMBase):
    """FedPepTAO: prefix KV cache + selective-layer personalization."""

    def __init__(self, args):
        args.vlm_mode = 'fedpeptao'
        super().__init__(args)

        # Infer prefix encoder architecture from the first GPU model
        m = self.gpu_models[0]
        cfg = m.hf_model.config
        self._n_prefix    = m.n_prefix_tokens
        self._n_layers    = cfg.num_hidden_layers
        self._n_kv_heads  = getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)
        self._head_dim    = cfg.hidden_size // cfg.num_attention_heads
        self._prompt_layer_list = m.prompt_layer_list   # default: all 32 layers

    def _global_layer_count(self):
        return len({i for i in self._prompt_layer_list
                    if 0 <= i < self._n_layers})

    def global_private_parameter_counts(self, cid=0):
        trainable = self._state_numel(self.client_adapters[cid])
        global_params = trainable * self._global_layer_count() // self._n_layers
        return global_params, trainable - global_params

    def communication_download_bytes(self, cid):
        total = self._state_bytes(self.server_adapter)
        return total * self._global_layer_count() // self._n_layers

    def server_aggre(self):
        """FedAvg over prefix encoder params, then apply per-client personalization.

        Steps:
          1. Weighted average of ALL clients' prefix_encoder.embedding.weight.
          2. server_adapter = averaged result (global model).
          3. Each client's new adapter = merge(local, global, prompt_layer_list):
             - prompt_layer_list layers  → replaced with global values
             - other layers              → kept from client's own training
        """
        weights = self.client_weight

        # ── Step 1: FedAvg over all layers ──────────────────────────
        agg = {}
        for key in self.client_adapters[0]:
            agg[key] = torch.zeros_like(
                self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg

        # ── Step 2: Personalized merge for each client ───────────────
        for cid in range(self.args.n_clients):
            self.client_adapters[cid] = _merge_adapters(
                local_sd          = self.client_adapters[cid],
                global_sd         = agg,
                prompt_layer_list = self._prompt_layer_list,
                n_prefix          = self._n_prefix,
                n_layers          = self._n_layers,
                n_kv_heads        = self._n_kv_heads,
                head_dim          = self._head_dim,
            )
