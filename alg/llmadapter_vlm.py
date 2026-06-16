"""LLM-Adapters for VLM (LLaVA-Med).

Adaptation of LLM-Adapters (Hu et al., EMNLP 2023) to generative medical VQA:
  - CLIP vision tower: always frozen.
  - Connector (mm_projector, mlp2x_gelu): fully trainable (weights + biases).
  - Mistral-7B LLM: series Bottleneck Adapter inserted after each decoder
    layer's MLP sub-layer.  Original LLM weights are frozen.

Adapter architecture per layer:
    new_output = MLP(x) + adapter(MLP(x))
    adapter    = Linear(d→r) → GELU → Linear(r→d)   (near-zero init)
    d = hidden_size = 4096,  r = adapter_size (default 64)

Parameter counts (adapter_size=64):
  - Adapter (32 layers × 2 Linear(4096,64) + biases): ≈ 16.9 M
  - Connector (mm_projector):                          ≈ 21.0 M
  - Total trainable:                                   ≈ 37.9 M  (~0.53% of 7B)

Communication cost per round (bf16): ≈ 75.8 MB
(vs. LoRA r=8: ≈ 41 MB;  BitFit: ≈ 40 MB;  FedPepTAO: ≈ 43 MB)

FedAvg aggregates all trainable parameters each round.

Reference: Hu et al., "LLM-Adapters: An Adapter Family for Parameter-Efficient
           Fine-Tuning of Large Language Models", EMNLP 2023.
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class llmadapter_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'adapter'
        super().__init__(args)

    def server_aggre(self):
        """FedAvg over all trainable params (connector weights+biases + adapter params)."""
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
