"""FFA-LoRA for VLM.

lora_A : frozen (random init, not trained, not aggregated, shared across clients)
lora_B : trained and aggregated (equal-weight 1/N)
connector: trained and aggregated (equal-weight 1/N)

Note: lora_A is frozen so it never appears in the trainable adapter dict; the
shared identical init is guaranteed by FedVLMBase (replica LoRA sync).
"""

import copy
import torch
from alg.base_vlm import FedVLMBase


class ffalora_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'ffalora'
        super().__init__(args)

    def server_aggre(self):
        """Equal-weight average over lora_B + connector (lora_A untouched)."""
        n = self.args.n_clients
        agg = {}
        for key in self.client_adapters[0]:
            if 'lora_A' in key:
                # lora_A is frozen – take from any client (all identical)
                agg[key] = copy.deepcopy(self.client_adapters[0][key])
                continue
            acc = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
            for cid in range(n):
                acc += self.client_adapters[cid][key].float()
            acc /= n
            agg[key] = acc.to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg
        for cid in range(n):
            self.client_adapters[cid] = copy.deepcopy(agg)
