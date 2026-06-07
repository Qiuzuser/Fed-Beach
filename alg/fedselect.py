"""FedSelect: Personalized Federated Learning with Customized Selection of Parameters.

Reference: "FedSelect: Personalized Federated Learning with Customized Selection of
Parameters for Fine-Tuning", CVPR 2024. arXiv:2404.02478.
Code reference: https://github.com/mmendiet/FedSelect

Adaptation notes for BiomedCLIP:
  - Original FedSelect targets full ResNet-18 with all parameters trainable.
  - Here the BiomedCLIP ViT backbone is frozen; FedSelect operates ONLY on the
    lightweight adapter (two Linear layers with bias), which is the trainable
    component of BiomedCLIPFedSelectClassifier.
  - The binary mask is built exclusively from trainable parameters so that the
    mask-list index aligns correctly with the optimizer parameter order.
  - All algorithmic details (alternating SGD, delta-based mask promotion,
    masked FedAvg aggregation) match the official implementation exactly.

Key hyper-parameters (all via getattr with defaults):
    args.lr              -- learning rate          (official default: 0.05; for adapter: 0.001)
    args.la_epochs       -- local epochs per round (official default: 15; for adapter: 5)
    args.prune_percent   -- fraction to promote per update cycle   (default: 25 → 0.25)
    args.prune_target    -- max fraction of local params allowed   (default: 80 → 0.80)
    args.lth_epoch_iters -- rounds between mask updates            (default: 3)
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import OrderedDict

from util.modelsel import modelsel
from util.traineval import test


# ---------------------------------------------------------------------------
# Mask initialisation
# ---------------------------------------------------------------------------

def _init_mask_zeros_trainable(model):
    """All-zero binary mask for trainable parameters only.

    mask=0 → global (aggregated); mask=1 → local (private).
    Only trainable params are included so the mask-list index aligns with
    the list of params passed to _MaskLocalAltSGD.
    """
    mask = OrderedDict()
    for name, param in model.named_parameters():
        if param.requires_grad:
            mask[name] = torch.zeros_like(param)
    return mask


# ---------------------------------------------------------------------------
# Delta-based mask promotion  (adapted from fedselect/lottery_ticket.py)
# ---------------------------------------------------------------------------

def _get_mask_from_delta(prune_percent, current_sd, prev_sd, current_mask,
                         bound=0.80, invert=True):
    """Promote global params to local based on per-round weight delta.

    With invert=True (the FedSelect default):
      - Looks at positions currently marked global (mask=0).
      - Computes |theta_t - theta_{t-k}| for those positions.
      - Promotes the top `prune_percent` fraction (highest delta) to local (mask=1).
      - Skips a layer if its local fraction already exceeds `bound`.

    Only 'weight' keys are updated; 'bias' masks remain unchanged (all global).
    This matches the official lottery_ticket.get_mask_from_delta behaviour.

    Args:
        prune_percent : float in (0,1) — fraction of global params to promote
        current_sd    : full model state_dict after latest training
        prev_sd       : full model state_dict at previous mask-update checkpoint
        current_mask  : OrderedDict (trainable keys only) with current 0/1 mask
        bound         : maximum allowed local fraction per layer
        invert        : True for FedSelect's "promote global→local" mode

    Returns:
        Updated mask OrderedDict (same keys as current_mask).
    """
    if not current_mask:
        return current_mask

    sample_device = next(iter(current_mask.values())).device
    return_mask = copy.deepcopy(current_mask)

    for name, m in return_mask.items():
        # Only process weight tensors (skip bias, BN params, etc.)
        if 'weight' not in name:
            continue
        if name not in current_sd or name not in prev_sd:
            continue

        # Sparsity bound check: skip if already too many local params
        n_ones = m.count_nonzero().item()
        n_total = m.numel()
        if invert and (n_total > 0) and (n_ones / n_total > bound):
            continue

        delta = np.abs(
            current_sd[name].cpu().float().numpy() -
            prev_sd[name].cpu().float().numpy()
        )
        m_np = m.cpu().numpy()

        if invert:
            # Among global (mask=0) positions, pick top prune_percent as new local
            global_delta = delta[m_np == 0]
            if global_delta.size == 0:
                continue
            sorted_d = np.sort(global_delta)
            cutoff_idx = int(np.round((1 - prune_percent) * sorted_d.size))
            cutoff = sorted_d[min(cutoff_idx, sorted_d.size - 1)]
            new_mask_np = np.where(
                (delta >= cutoff) & (m_np == 0), 1, m_np
            ).astype(m_np.dtype)
        else:
            # Among local (mask=1) positions, prune bottom prune_percent back to global
            local_delta = delta[m_np == 1]
            if local_delta.size == 0:
                continue
            sorted_d = np.sort(local_delta)
            cutoff_idx = int(np.round(prune_percent * sorted_d.size))
            cutoff = sorted_d[min(cutoff_idx, sorted_d.size - 1)]
            new_mask_np = np.where(delta <= cutoff, 0, m_np).astype(m_np.dtype)

        return_mask[name] = torch.from_numpy(new_mask_np).to(sample_device)

    return return_mask


# ---------------------------------------------------------------------------
# Mask-Local-Alternating SGD  (adapted from fedselect/pflopt/optimizers.py)
# ---------------------------------------------------------------------------

class _MaskLocalAltSGD(optim.Optimizer):
    """SGD with alternating updates driven by a binary mask.

    toggle=True  → p -= lr * mask        * grad   (update LOCAL  params)
    toggle=False → p -= lr * (1 - mask)  * grad   (update GLOBAL params)

    The mask_list aligns 1-to-1 with the list of parameters provided;
    params must therefore come from model.named_parameters() filtered to
    requires_grad=True, in the same order as the mask OrderedDict.

    Adapted from MaskLocalAltSGD in the official FedSelect repository.
    """

    def __init__(self, params, mask: OrderedDict, lr: float = 0.01):
        if mask is None:
            raise ValueError("_MaskLocalAltSGD requires a non-None mask")
        self.mask_list = [v.long() for v in mask.values()]
        self._toggle = True
        super().__init__(list(params), dict(lr=lr))

    def toggle(self):
        self._toggle = not self._toggle

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            step = 0
            for p in group['params']:
                if p.grad is None:
                    continue
                m = self.mask_list[step]
                if self._toggle:
                    p.data.add_(m.to(p.device) * p.grad.data, alpha=-group['lr'])
                else:
                    p.data.add_((1 - m.to(p.device)) * p.grad.data, alpha=-group['lr'])
                step += 1
        return loss


# ---------------------------------------------------------------------------
# Local training (two-pass alternating, adapted from fedselect/pflopt/optimizers.py)
# ---------------------------------------------------------------------------

def _local_alt(model, criterion, optimizer, dataloader, device):
    """One epoch of alternating local training.

    Pass 1 (toggle=True) : update local  (mask=1) params.
    Pass 2 (toggle=False): update global (mask=0) params.
    Each pass iterates the full dataloader once.

    Returns:
        Average loss over both passes.
    """
    # --- Pass 1: local params (mask=1) ---
    loss1 = 0.0
    for data, target in dataloader:
        data = data.to(device).float()
        target = target.to(device).long()
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, target)
        loss1 += loss.item()
        loss.backward()
        optimizer.step()
    loss1 /= max(len(dataloader), 1)
    optimizer.toggle()          # now toggle=False

    # --- Pass 2: global params (mask=0) ---
    loss2 = 0.0
    for data, target in dataloader:
        data = data.to(device).float()
        target = target.to(device).long()
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, target)
        loss2 += loss.item()
        loss.backward()
        optimizer.step()
    loss2 /= max(len(dataloader), 1)
    optimizer.toggle()          # restore toggle=True for next epoch

    return (loss1 + loss2) / 2.0


# ---------------------------------------------------------------------------
# Server-side masked FedAvg (adapted from fedselect/broadcast.py)
# ---------------------------------------------------------------------------

def _fedselect_communication(server_model, client_models, client_masks, client_weights):
    """Aggregate global (mask=0) parameters via weighted average; local (mask=1) untouched.

    Algorithm (matches official broadcast.py):
      1. For each client, accumulate weighted global-param values and counts.
      2. Divide each accumulator by total weight at that position → average.
      3. Broadcast the global average back to ALL clients at their mask=0 positions.
      4. Local (mask=1) positions of each client remain unchanged.

    Args:
        server_model   : reference model (its state_dict receives the global average)
        client_models  : list of per-client nn.Module instances
        client_masks   : list of per-client OrderedDicts (trainable keys, 0/1 values)
        client_weights : list of per-client aggregation weights (should sum to 1)

    Returns:
        (server_model, client_models) with global positions synchronised.
    """
    server_sd = server_model.state_dict()
    client_sds = [m.state_dict() for m in client_models]

    accum_w = OrderedDict()   # weighted sum of global-param values
    accum_c = OrderedDict()   # weighted sum of global-param counts

    for w, sd, mask in zip(client_weights, client_sds, client_masks):
        for key in mask.keys():
            if 'weight' not in key and 'bias' not in key:
                continue
            if key not in sd:
                continue
            global_indicator = (1 - mask[key]).float().to(sd[key].device)
            contribution = sd[key].float() * global_indicator * w
            count = global_indicator * w
            if key not in accum_w:
                accum_w[key] = contribution
                accum_c[key] = count
            else:
                accum_w[key] = accum_w[key] + contribution
                accum_c[key] = accum_c[key] + count

    # Normalise: weighted average at global positions
    global_avg = {}
    for key in accum_w:
        denom = accum_c[key]
        nonzero = denom != 0
        avg = accum_w[key].clone()
        avg[nonzero] = avg[nonzero] / denom[nonzero]
        global_avg[key] = avg

    with torch.no_grad():
        # Update server model
        for key, val in global_avg.items():
            if key in server_sd:
                server_sd[key].copy_(val.to(server_sd[key].device))

        # Broadcast to each client: only overwrite global (mask=0) positions
        for sd, mask in zip(client_sds, client_masks):
            for key in mask.keys():
                if 'weight' not in key and 'bias' not in key:
                    continue
                if key not in global_avg or key not in sd:
                    continue
                global_pos = (mask[key] == 0)
                sd[key][global_pos] = global_avg[key][global_pos].to(sd[key].device)

    return server_model, client_models


# ---------------------------------------------------------------------------
# Main federated algorithm class
# ---------------------------------------------------------------------------

class fedselect(torch.nn.Module):
    """FedSelect federated learning algorithm for BiomedCLIP.

    Per-client state:
        client_masks[i]         : mask used for NEXT round's training (updated after mask-update rounds)
        client_masks_for_agg[i] : mask used for THIS round's aggregation/broadcast
                                  (snapshot taken at the start of client_train, before any update)
        client_sd_prev[i]       : state_dict snapshot at last mask-update checkpoint
        optimizers[i]           : _MaskLocalAltSGD instance (rebuilt after each mask update)

    Training flow per round (exactly matches official fedselect_algorithm):
        1. client_train:
             a. Save current mask as client_masks_for_agg[i]  (pre-update snapshot)
             b. la_epochs of _local_alt (two-pass alternating SGD with current mask)
             c. If round > 0 and round % lth_epoch_iters == 0:
                  update client_masks[i] via delta_update (for next round)
                  save client_sd_prev[i] = current state_dict
                  rebuild optimizer with new mask
        2. server_aggre:
             Uses client_masks_for_agg (the pre-update masks) for both
             accumulation and broadcasting — matching official's use of client_masks_prev
             which holds the mask BEFORE any in-round update.
    """

    def __init__(self, args):
        super(fedselect, self).__init__()
        self.server_model, self.client_model, self.client_weight = modelsel(
            args, args.device)

        self.la_epochs = int(getattr(args, 'la_epochs', 5))
        self.prune_percent = getattr(args, 'prune_percent', 25) / 100.0
        self.prune_target = getattr(args, 'prune_target', 80) / 100.0
        self.lth_epoch_iters = int(getattr(args, 'lth_epoch_iters', 3))
        self.lr = args.lr
        self.args = args
        self.loss_fun = nn.CrossEntropyLoss()

        n = args.n_clients

        # Masks used for training (updated after each mask-update round)
        self.client_masks = [
            _init_mask_zeros_trainable(self.client_model[i]) for i in range(n)
        ]
        # Masks used for aggregation/broadcast this round
        # (pre-update snapshot, matches official client_masks_prev used in server step)
        self.client_masks_for_agg = [
            _init_mask_zeros_trainable(self.client_model[i]) for i in range(n)
        ]

        # Snapshot state dicts for delta computation
        self.client_sd_prev = [
            copy.deepcopy(self.client_model[i].state_dict()) for i in range(n)
        ]

        # Alternating SGD optimizers — one per client
        self.optimizers = [
            _MaskLocalAltSGD(
                [p for p in self.client_model[i].parameters() if p.requires_grad],
                self.client_masks[i],
                lr=self.lr,
            )
            for i in range(n)
        ]

    def client_train(self, c_idx, dataloader, round):
        """Local training for client c_idx at communication round `round`.

        Exactly matches the official FedSelect fedselect_algorithm flow:
          1. client_mask = client_masks_prev[i]   (pre-update mask)
          2. train_personalized(model, ldr_train, client_mask, args)
          3. Accumulate to server using client_mask  (pre-update)
          4. if round % lth_iters == 0 and round != 0:
                 client_mask = delta_update(...)
                 client_masks_prev[i] = client_mask   (now updated for next round)
        """
        model = self.client_model[c_idx]
        model.train()

        # --- Step 1: snapshot pre-update mask for use in server_aggre this round ---
        # (matches official: server uses client_masks_prev which is the mask BEFORE this round's update)
        self.client_masks_for_agg[c_idx] = copy.deepcopy(self.client_masks[c_idx])

        # --- Step 2: train with current (pre-update) mask ---
        total_loss = 0.0
        for _ in range(self.la_epochs):
            total_loss = _local_alt(
                model, self.loss_fun, self.optimizers[c_idx],
                dataloader, self.args.device,
            )

        # --- Step 3: update mask AFTER training (matches official order) ---
        if round > 0 and round % self.lth_epoch_iters == 0:
            curr_sd = model.state_dict()
            prev_sd = self.client_sd_prev[c_idx]
            new_mask = _get_mask_from_delta(
                self.prune_percent, curr_sd, prev_sd,
                self.client_masks[c_idx],
                bound=self.prune_target, invert=True,
            )
            self.client_masks[c_idx] = new_mask        # takes effect from NEXT round
            self.client_sd_prev[c_idx] = copy.deepcopy(curr_sd)
            self.optimizers[c_idx] = _MaskLocalAltSGD(
                [p for p in model.parameters() if p.requires_grad],
                new_mask,
                lr=self.lr,
            )

        return total_loss, 0.0   # accuracy computed separately in client_eval

    def server_aggre(self):
        # Use client_masks_for_agg (pre-update, snapshot from client_train this round)
        # This matches official: server broadcasts using client_masks_prev (before any delta update)
        self.server_model, self.client_model = _fedselect_communication(
            self.server_model, self.client_model,
            self.client_masks_for_agg, self.client_weight,
        )

    def client_eval(self, c_idx, dataloader):
        loss, acc = test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return loss, acc

    def server_eval(self, dataloader):
        loss, acc = test(
            self.server_model, dataloader, self.loss_fun, self.args.device)
        return loss, acc
