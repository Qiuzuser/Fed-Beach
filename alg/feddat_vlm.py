"""FedDAT for VLM (LLaVA-Med).

Adaptation of FedDAT (Chen et al., AAAI 2024) to generative medical VQA:
  - CLIP vision tower: always frozen.
  - Connector (mm_projector):  trainable — aggregated via FedAvg.
  - Mistral-7B LLM: Dual-Adapter Teacher (DAT) after each decoder MLP.

Adapter architecture per layer  (adapter_size=64, hidden_size=4096):
  adapter_s  (As,  global) : Linear(d→r)→GELU→Linear(r→d) — communicated
  adapter_c  (Ac,  local ) : same architecture            — never communicated
  adapter_s_hat (Âs, frozen): copy of As updated each round — never communicated

Training objective per mini-batch (two forward passes):
  L_s    = CE(As only) + α · KL(As ‖ DAT.detach())      # As ← distilled from DAT
  L_DAT  = CE(DAT)     + β · KL(DAT ‖ As.detach())      # Ac ← regularised by As
  Total  = L_s + L_DAT   (single combined backward)

Server aggregation (FedAvg):
  Aggregates: connector (mm_projector) + adapter_s
  Keeps local: adapter_c   (never leaves the client)

Parameter counts (adapter_size=64, Mistral-7B):
  adapter_s  (×32 layers): ≈ 16.9 M  — communicated
  adapter_c  (×32 layers): ≈ 16.9 M  — local only
  connector:               ≈ 21.0 M  — communicated
  adapter_s_hat:           ≈ 16.9 M  — frozen, not counted
  Total trainable:         ≈ 54.8 M  (~0.77% of 7B)
  Communication overhead:  ≈ 75.8 MB (connector + adapter_s, bf16)

Inference: only adapter_s ('global' mode); identical overhead to Adapter baseline.

Reference: Chen et al., "FedDAT: An Approach for Foundation Model Finetuning
           in Multi-Modal Heterogeneous Federated Learning", AAAI 2024.
"""

import copy
import torch
from alg.base_vlm import FedVLMBase
from util.train_vlm import eval_vlm


class feddat_vlm(FedVLMBase):
    def __init__(self, args):
        args.vlm_mode = 'feddat'
        super().__init__(args)

    @staticmethod
    def _is_global_key(key):
        return ('.adapter_s.' in key and '.adapter_s_hat.' not in key) \
            or 'mm_projector' in key

    def global_private_parameter_counts(self, cid=0):
        state = self.client_adapters[cid]
        global_params = self._state_numel(
            {k: v for k, v in state.items() if self._is_global_key(k)})
        return global_params, self._state_numel(state) - global_params

    def communication_upload_bytes(self, cid):
        return self._state_bytes(
            {k: v for k, v in self.client_adapters[cid].items()
             if self._is_global_key(k)})

    def communication_download_bytes(self, cid):
        return self._state_bytes(
            {k: v for k, v in self.server_adapter.items()
             if self._is_global_key(k)})

    def client_eval(self, cid: int, dataloader, max_samples: int = None):
        """Personalized eval: load client state (adapter_s + adapter_c) and
        switch to 'personal' inference mode so both adapters contribute."""
        gpu_id = cid % self.n_gpus
        with self.gpu_locks[gpu_id]:
            model = self.gpu_models[gpu_id]
            model.load_trainable_state_dict(self.client_adapters[cid])
            model._feddat_infer_mode = 'personal'
            try:
                return eval_vlm(model, dataloader, f'cuda:{gpu_id}',
                                max_samples=max_samples)
            finally:
                model._feddat_infer_mode = 'global'

    def server_aggre(self):
        """FedAvg over connector + adapter_s; adapter_c remains client-local.

        Key filter:
          '.adapter_s.'     matches adapter_s   (global, communicated)
          '.adapter_s_hat.' matches adapter_s_hat — excluded (frozen, not in state dict)
          '.adapter_c.'     matches adapter_c   (local, skipped here)
          'mm_projector'    connector            (communicated)

        Note: '.adapter_s.' and '.adapter_s_hat.' are distinguishable because
        the character after 'adapter_s' is '.' (dot) vs '_' (underscore).
        """
        weights = self.client_weight

        global_keys = {
            k for k in self.client_adapters[0]
            if ('.adapter_s.' in k and '.adapter_s_hat.' not in k)
            or 'mm_projector' in k
        }

        # Weighted average over global keys
        agg = {}
        for key in global_keys:
            agg[key] = torch.zeros_like(
                self.client_adapters[0][key], dtype=torch.float32)
            for cid, w in enumerate(weights):
                agg[key] += w * self.client_adapters[cid][key].float()
            agg[key] = agg[key].to(self.client_adapters[0][key].dtype)

        self.server_adapter = agg

        # Distribute: overwrite each client's global keys; leave adapter_c intact
        for cid in range(self.args.n_clients):
            for key in global_keys:
                self.client_adapters[cid][key] = agg[key].clone()
