"""FedLoRA for VLM: aggregate all LoRA params + connector."""

import copy
import torch
from alg.base_vlm import FedVLMBase


class fedavglora_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'fedavglora'
        super().__init__(args)

    def server_aggre(self):
        """FedAvg over all trainable params (lora_A + lora_B + connector)."""
        weights = self.client_weight
        agg = {}
        for key in self.client_adapters[0]:
            agg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg
        for cid in range(self.args.n_clients):
            self.client_adapters[cid] = copy.deepcopy(agg)
