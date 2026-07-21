"""Surgical Fine-Tuning + FedAvg for VLM (LLaVA-Med).

Adaptation of Surgical Fine-Tuning (Guo et al., NeurIPS 2022) to federated
generative medical VQA:
  - CLIP vision tower: always frozen.
  - Connector (mm_projector): full parameters, aggregated via FedAvg.
  - Mistral-7B LLM: first `surgical_n_layers` decoder layers, ALL parameters,
    aggregated via FedAvg. Remaining layers (depth > surgical_n_layers) frozen.

Layer selection rationale:
  The Surgical FT paper shows that for input-level distribution shifts (e.g.,
  imaging modality / anatomical heterogeneity as in SLAKE), fine-tuning only
  early layers outperforms both full fine-tuning and LoRA. Early transformer
  layers encode low-level visual-semantic alignment; updating them lets the
  model adapt to domain-specific statistics while frozen deeper layers preserve
  general task knowledge and reduce overfitting to individual clients.

FedAvg integration:
  All trainable parameters (selected layers + connector) are communicated each
  round. No personalization (A_G == A_P by design). The motivation is improved
  generalisation to unseen domains (A_U) via reduced overfitting.

Parameter counts (surgical_n_layers=8, Mistral-7B):
  Decoder layers 0–7 : ≈ 1 744 M  (≈ 218 M × 8)  — communicated
  Connector (projector): ≈   21 M                  — communicated
  Total trainable      : ≈ 1 765 M  (~24.5 % of 7.2 B)
  Communication per round: ≈ 3.5 GB (bf16)

Memory per GPU (8-bit AdamW, GC enabled):
  Model bf16     : ~14.4 GB
  Gradients bf16 :  ~3.5 GB
  8-bit Adam m+v :  ~3.5 GB
  Activations GC :  ~1.5 GB
  Total          : ~23 GB  → fits A100 40 GB / H100 80 GB

Reference: Guo et al., "Surgical Fine-Tuning Improves Adaptation to
           Distribution Shifts", NeurIPS 2022.
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class surgicalft_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'surgical'
        super().__init__(args)

    def server_aggre(self):
        """FedAvg over all trainable params (selected decoder layers + connector)."""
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
