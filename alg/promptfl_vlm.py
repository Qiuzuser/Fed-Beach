"""PromptFL for VLM (LLaVA-Med).

Adaptation of PromptFL (Guo et al., 2022) to generative medical VQA:
  - Foundation model (LLaVA-Med) is fully frozen.
  - Only n_prompt learnable prefix-embedding vectors are trained per client.
  - FedAvg aggregates the prompt embeddings across clients each round.

Communication cost: n_prompt × hidden_size floats per client per round,
e.g. 16 × 4096 × 2 bytes (bf16) ≈ 128 KB  (vs. ~74 MB for LoRA r=8).
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class promptfl_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'prompt'
        super().__init__(args)

    def server_aggre(self):
        """FedAvg over prompt_embeddings (the only trainable parameter)."""
        weights = self.client_weight
        agg = {}
        for key in self.client_adapters[0]:
            agg[key] = torch.zeros_like(
                self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg
        for cid in range(self.args.n_clients):
            self.client_adapters[cid] = copy.deepcopy(agg)
