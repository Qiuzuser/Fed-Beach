"""BitFit for VLM (LLaVA-Med).

Adaptation of BitFit (Ben Zaken et al., ACL 2022) to generative medical VQA:
  - CLIP vision tower: always frozen.
  - Connector (mm_projector, mlp2x_gelu): fully trainable (weights + biases).
  - Mistral-7B LLM: bias-only parameters.
    Mistral-7B uses bias=False in all Linear layers and RMSNorm has no bias,
    so in practice the LLM contributes zero bias params.
    Effective trainable set = connector only (~20 M params, ~0.27% of 7B).

FedAvg aggregates all trainable parameters each round.
Communication cost ≈ 20 M × 2 bytes (bf16) ≈ 38 MB per round.

Reference: Ben Zaken et al., "BitFit: Simple Parameter-efficient Fine-tuning
           for Transformer-based Masked Language-models", ACL 2022.
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class bitfit_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'bitfit'
        super().__init__(args)

    def server_aggre(self):
        """FedAvg over all trainable params (connector weights+biases + LLM biases)."""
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
