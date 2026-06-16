"""FedSA-LoRA for VLM.

Aggregation strategy:
  - lora_A   : FedAvg (shared global)
  - connector: FedAvg (shared global)
  - lora_B   : kept local (personalised, NOT broadcast)

Server eval uses aggregated lora_A + connector + averaged lora_B (the latter for
evaluation purposes only). Client eval uses each client's own lora_B.
Eval is handled by the base class (client_eval loads client_adapters[cid];
server_eval loads server_adapter).
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class fedsalora_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'lora'
        super().__init__(args)

    def server_aggre(self):
        weights = self.client_weight

        # Aggregate lora_A + connector (everything except lora_B).
        agg = {}
        for key in self.client_adapters[0]:
            if 'lora_B' in key:
                continue
            agg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        # Average lora_B for server evaluation only.
        lora_b_avg = {}
        for key in self.client_adapters[0]:
            if 'lora_B' in key:
                lora_b_avg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
                for cid, w in enumerate(weights):
                    lora_b_avg[key] += w * self.client_adapters[cid][key].float()
                lora_b_avg[key] = lora_b_avg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = {**agg, **lora_b_avg}

        # Broadcast only lora_A + connector; preserve each client's own lora_B.
        for cid in range(self.args.n_clients):
            for key, val in agg.items():
                self.client_adapters[cid][key] = copy.deepcopy(val)
