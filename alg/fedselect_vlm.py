"""FedSelect: Personalised Federated Learning for VLM (LLaVA-Med).

Adaptation of FedSelect (Tamirisa et al., CVPR 2024) to federated generative
medical VQA with LLaVA-Med:

  - CLIP vision tower : always frozen.
  - Connector (mm_projector) : full parameters, FedAvg over ALL clients every round.
  - Mistral-7B LLM : each client selects its top-`select_frac` decoder layers
    by local gradient L2 norm each round. Only the selected layers are trained
    and communicated to the server each round.

Parameter count
  client_adapters[cid] : selected 8/32 decoder layers + connector  (~25 % of LLM)
  server_adapter        : ALL 32 decoder layers + connector + other LLM params
                          (full model state, built by accumulating selective updates)
  Communication per round (8 layers + projector, bf16):
    ≈ (1 744 M + 21 M) × 2 bytes ≈ 3.5 GB   (~25 % of the 7 B LLM)

Personalisation mechanism
  _load_client_to_gpu:
    1. Load server_adapter (all 32 layers) → model.   [non-selected layers = global]
    2. Overlay client_adapters[cid] (selected layers + connector).  [personalised]
  After server_aggre:
    - server_adapter[layer]: weighted avg of selecting clients OR retained prev value.
    - client_adapters[cid]: client's locally-trained selected layers + updated connector.

Selection criterion
  Gradient L2 norm per decoder layer computed on `probe_batches` local mini-
  batches.  High gradient norm ≈ high local Fisher information for that layer.

Memory per GPU (Mistral-7B, select_frac=0.25, i.e. 8 of 32 layers):
  Model bf16                : 14.4 GB
  Probe gradients (all 32L) : 14.0 GB  (temporary; zeroed after probe)
  8-bit Adam (8L selected)  :  3.5 GB  (fresh per-round; selected layers only)
  Activations (GC)          :  1.5 GB
  Peak per GPU              : ~33 GB   → A100(40 GB) / H100(80 GB) both fit

Reference:
  Tamirisa et al., "FedSelect: Personalised Federated Learning with Customised
  Selection of Parameters for Fine-Tuning", CVPR 2024. arXiv:2404.02478.
"""

import torch
import bitsandbytes as bnb

from util.train_vlm import eval_vlm
from alg.base_vlm import FedVLMBase


class fedselect_vlm(FedVLMBase):
    """FedSelect: per-round gradient-based layer selection + selective FedAvg."""

    def __init__(self, args):
        args.vlm_mode = 'fedselect'
        self._select_frac   = getattr(args, 'fedselect_frac',  0.25)
        self._probe_batches = getattr(args, 'fedselect_probe', 2)
        super().__init__(args)

        n_layers = len(self.gpu_models[0].hf_model.model.layers)
        self._n_select = max(1, int(self._select_frac * n_layers))
        # Per-client layer masks: set of selected layer indices.
        # Empty until after the first client_train() of each client.
        self.client_masks = [set() for _ in range(args.n_clients)]

        print(f'[FedSelect] select_frac={self._select_frac:.2f}  '
              f'→ {self._n_select}/{n_layers} layers selected per client per round')

    def parameter_metrics(self, cid=0):
        if self.client_masks[cid]:
            trainable = self._state_numel(self.client_adapters[cid])
        else:
            model = self.gpu_models[0].hf_model.model
            trainable = sum(
                p.numel() for layer in model.layers[:self._n_select]
                for p in layer.parameters())
            trainable += sum(p.numel() for p in model.mm_projector.parameters())
        _, total = self.gpu_models[0].count_trainable_params()
        percentage = 100.0 * trainable / total if total else 0.0
        return {
            'trainable_params': int(trainable),
            'trainable_percentage': float(percentage),
            'total_params': int(total),
            'global_params': int(trainable),
            'private_params': 0,
        }

    # ── internal: load / save (override base class) ───────────────────

    def _load_client_to_gpu(self, cid: int, gpu_id: int):
        """Restore full server state, then overlay client's selected layers.

        Step 1: server_adapter (all 32 LLM layers + connector) → GPU model.
                Non-selected layers are at the global aggregated state.
        Step 2: client_adapters[cid] (selected layers + connector) → overlay.
                Client's locally-trained selected layers for personalisation.
        """
        model = self.gpu_models[gpu_id]
        # Step 1: Full server state
        model.load_trainable_state_dict(self.server_adapter)
        # Step 2: Overlay client's selected layers + connector
        client_state = self.client_adapters[cid]
        if client_state:
            param_dict = dict(model.hf_model.named_parameters())
            with torch.no_grad():
                for key, val in client_state.items():
                    if key in param_dict:
                        param_dict[key].data.copy_(val.to(param_dict[key].device))

    def _save_client_from_gpu(self, cid: int, gpu_id: int):
        """Save ONLY selected decoder layers + connector, not all 32 LLM layers.

        client_adapters[cid] = ~25% of LLM params + connector.
        The other 75% of LLM layers live in server_adapter and are restored
        from there at the start of each round via _load_client_to_gpu.
        """
        model = self.gpu_models[gpu_id]
        selected = self.client_masks[cid]
        state = {}
        for name, param in model.hf_model.named_parameters():
            if 'model.layers.' in name:
                try:
                    li = int(name.split('model.layers.')[1].split('.')[0])
                except (IndexError, ValueError):
                    li = -1
                if li in selected:
                    state[name] = param.detach().cpu()
            elif 'model.mm_projector' in name:
                state[name] = param.detach().cpu()
        self.client_adapters[cid] = state

    # ── gradient probe ────────────────────────────────────────────────

    def _compute_layer_importance(self, model, dataloader, device):
        """Return per-layer gradient L2 norms after a short probe pass.

        Runs `probe_batches` forward-backward passes on local data.  Gradient
        squared norms are accumulated across batches then square-rooted.
        All gradients are zeroed before returning so they do not contaminate the
        subsequent training loop.
        """
        layers = model.hf_model.model.layers
        n_layers = len(layers)
        sq_norms = [0.0] * n_layers

        model.hf_model.train()
        for i, (images, questions, answers) in enumerate(dataloader):
            if i >= self._probe_batches:
                break
            loss = model.forward_loss(images, questions, answers, device)
            loss.backward()
            with torch.no_grad():
                for li, layer in enumerate(layers):
                    for p in layer.parameters():
                        if p.grad is not None:
                            sq_norms[li] += p.grad.norm(dtype=torch.float32).item() ** 2
            for p in model.hf_model.parameters():
                if p.grad is not None:
                    p.grad.zero_()

        return [s ** 0.5 for s in sq_norms]

    # ── client training ───────────────────────────────────────────────

    def client_train(self, cid, dataloader, round_idx, gpu_id=None,
                     local_steps=None):
        """Gradient probe → layer selection → gradient-masked local training.

        Steps:
          1. Load: server state + client overlay (_load_client_to_gpu).
          2. Probe: rank LLM layers by gradient L2 norm.
          3. Select top-k layers; update client_masks[cid].
          4. Fresh 8-bit AdamW for selected params + connector only.
          5. Train with gradient masking (zero grads for non-selected layers).
          6. Save selected layers + connector (_save_client_from_gpu).
        """
        if gpu_id is None:
            gpu_id = cid % self.n_gpus
        device = f'cuda:{gpu_id}'

        with self.gpu_locks[gpu_id]:
            memory_devices = self._start_memory_tracking(gpu_id)
            self._record_download(cid)
            try:
                self._load_client_to_gpu(cid, gpu_id)
                model = self.gpu_models[gpu_id]

                # ── 1. Probe ──────────────────────────────────────────
                norms    = self._compute_layer_importance(model, dataloader, device)
                n_layers = len(model.hf_model.model.layers)
                ranked   = sorted(range(n_layers), key=lambda li: -norms[li])
                selected = set(ranked[:self._n_select])
                self.client_masks[cid] = selected

                # ── 2. Fresh optimizer: selected layers + connector only ──
                lr = getattr(self.args, 'lr', 2e-4)
                wd = getattr(self.args, 'weight_decay', 0.0)
                sel_params = []
                for li, layer in enumerate(model.hf_model.model.layers):
                    if li in selected:
                        sel_params.extend(list(layer.parameters()))
                sel_params.extend(
                    list(model.hf_model.model.mm_projector.parameters()))
                optimizer = bnb.optim.AdamW8bit(
                    sel_params, lr=lr, weight_decay=wd)

                # ── 3. Training loop with gradient masking ────────────
                model.hf_model.train()
                total_loss, n_batches = 0.0, 0

                for step, (images, questions, answers) in enumerate(dataloader):
                    if local_steps is not None and step >= local_steps:
                        break
                    optimizer.zero_grad()
                    loss = model.forward_loss(images, questions, answers, device)
                    if loss is None or (hasattr(loss, 'isnan') and loss.isnan()):
                        continue
                    loss.backward()

                    with torch.no_grad():
                        for li, layer in enumerate(model.hf_model.model.layers):
                            if li not in selected:
                                for p in layer.parameters():
                                    if p.grad is not None:
                                        p.grad.zero_()

                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches += 1

                # ── 4. Save selected layers + connector only ──────────
                self._save_client_from_gpu(cid, gpu_id)
                self._record_upload(cid)
            finally:
                self._finish_memory_tracking(cid, memory_devices)

        return total_loss / max(n_batches, 1), 0.0

    # ── client evaluation ─────────────────────────────────────────────

    def client_eval(self, cid: int, dataloader, max_samples: int = None):
        """Override to ensure non-selected layers are restored from server_adapter."""
        gpu_id = cid % self.n_gpus
        with self.gpu_locks[gpu_id]:
            self._load_client_to_gpu(cid, gpu_id)
            return eval_vlm(self.gpu_models[gpu_id], dataloader,
                            f'cuda:{gpu_id}', max_samples=max_samples)

    # ── server aggregation ────────────────────────────────────────────

    def server_aggre(self):
        """Selective-avg for server_adapter; update client_adapters to selected only.

        server_adapter (all 32 LLM layers):
          - Connector : full FedAvg over all clients.
          - Each decoder layer : weighted avg over clients that SELECTED it this round.
            If no client selected it this round → retain previous server_adapter value
            (accumulated from an earlier round when some client did select it).

        client_adapters[cid] (selected layers + connector only):
          - Selected layers : client's locally-trained values (personalisation).
          - Connector : updated from full FedAvg.
          - Non-selected layers : NOT stored here; restored from server_adapter at
            _load_client_to_gpu.
        """
        n = self.args.n_clients
        weights = self.client_weight

        # ── 1. Connector: full FedAvg ─────────────────────────────────
        connector_keys = [k for k in self.server_adapter
                          if 'model.mm_projector' in k]
        new_connector = {}
        for key in connector_keys:
            contributing = [cid for cid in range(n)
                            if key in self.client_adapters[cid]]
            if not contributing:
                new_connector[key] = self.server_adapter[key]
                continue
            total_w = sum(weights[cid] for cid in contributing)
            acc = torch.zeros_like(self.server_adapter[key], dtype=torch.float32)
            for cid in contributing:
                acc += (weights[cid] / total_w) * self.client_adapters[cid][key].float()
            new_connector[key] = acc.to(self.server_adapter[key].dtype)

        # ── 2. Decoder layers: selective avg + accumulation ───────────
        # Start from current server_adapter (preserves embed_tokens, norm, lm_head, etc.)
        new_server = dict(self.server_adapter)
        # Overwrite connector with fresh avg
        new_server.update(new_connector)
        # Overwrite each decoder layer selectively
        for key in list(self.server_adapter.keys()):
            if 'model.layers.' not in key:
                continue
            try:
                li = int(key.split('model.layers.')[1].split('.')[0])
            except (IndexError, ValueError):
                continue
            selecting = [cid for cid in range(n) if li in self.client_masks[cid]]
            if not selecting:
                # No client selected this layer → retain accumulated server value
                continue
            total_w = sum(weights[cid] for cid in selecting)
            sel_val = torch.zeros_like(self.server_adapter[key], dtype=torch.float32)
            for cid in selecting:
                if key in self.client_adapters[cid]:
                    sel_val += (weights[cid] / total_w) * self.client_adapters[cid][key].float()
            new_server[key] = sel_val.to(self.server_adapter[key].dtype)

        self.server_adapter = new_server

        # ── 3. Update client_adapters: keep selected, refresh connector ──
        for cid in range(n):
            mask = self.client_masks[cid]
            new_state = {}
            # Keep client's locally-trained selected layers
            for key, val in self.client_adapters[cid].items():
                if 'model.layers.' in key:
                    try:
                        li = int(key.split('model.layers.')[1].split('.')[0])
                    except (IndexError, ValueError):
                        li = -1
                    if li in mask:
                        new_state[key] = val
            # Update connector from full FedAvg
            for key, val in new_connector.items():
                new_state[key] = val.clone()
            self.client_adapters[cid] = new_state
