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

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        private = self._state_numel({k: v for k, v in state.items()
                                     if 'lora_B' in k})
        return self._state_numel(state) - private, private

    def communication_download_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.server_adapter.items()
                                  if 'lora_B' not in k})

    def communication_upload_bytes(self, cid):
        return self._state_bytes({k: v for k, v in self.client_adapters[cid].items()
                                  if 'lora_B' not in k})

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

        self.server_adapter.update(agg)

        # Broadcast only lora_A + connector; preserve each client's own lora_B.
        for cid in range(self.args.n_clients):
            for key, val in agg.items():
                self.client_adapters[cid][key] = copy.deepcopy(val)

    def prepare_global_evaluation(self):
        """Upload B once per evaluation event, never during training exchange."""
        weights = self.client_weight
        lora_b_avg = {}
        for key in self.client_adapters[0]:
            if 'lora_B' in key:
                lora_b_avg[key] = torch.zeros_like(self.client_adapters[0][key], dtype=torch.float32)
                for cid, w in enumerate(weights):
                    lora_b_avg[key] += w * self.client_adapters[cid][key].float()
                lora_b_avg[key] = lora_b_avg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter.update(lora_b_avg)
        uploaded = sum(self._state_bytes({k: v for k, v in state.items()
                                         if 'lora_B' in k})
                       for state, weight in zip(self.client_adapters, weights)
                       if weight > 0)
        with self._efficiency_lock:
            self._upload_bytes += uploaded
            self._evaluation_upload_bytes = (
                getattr(self, '_evaluation_upload_bytes', 0) + uploaded)
