"""Local private MLP for FedMedCLIP-Full.

Reference: /public/qky/fed/FedMedCLIP/nets/models.py  (BinaryStep, MaskedMLP, MLP)
           /public/qky/fed/FedMedCLIP/Ours.py          (mlp[i] = MLP(...))

Architecture
------------
LocalMLP follows the reference MLP class exactly:
    MaskedLinear(D, H) → BN → ReLU
    MaskedLinear(H, H) → BN → ReLU
    MaskedLinear(H, H) → BN → ReLU
    MaskedLinear(H, C)

MaskedLinear implements per-output learnable threshold with straight-through
binary masking (BinaryStep).  Rows whose mean absolute weight falls below the
learnable threshold are zeroed out during the forward pass, gradually pruning
less-informative connections.  This is the core "masked" contribution of the
original paper.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Straight-through binary step
# ---------------------------------------------------------------------------

class BinaryStep(torch.autograd.Function):
    """Hard threshold at 0.01 with straight-through gradient.

    Forward:  step(x) = 1 if x > 0.01 else 0
    Backward: pass gradient through only where |x| <= 1  (STE clipping)
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x > 0.01).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output * (torch.abs(x) <= 1.0).float()


# ---------------------------------------------------------------------------
# Masked Linear
# ---------------------------------------------------------------------------

class MaskedLinear(nn.Module):
    """Linear layer with per-output learnable magnitude threshold.

    Masking rule (per forward pass):
        row_mean[i] = mean(|W[i, :]|)
        mask[i, :] = BinaryStep(row_mean[i] - threshold[i])
        output     = (W * mask) @ x + b

    Parameters
    ----------
    in_features  : int
    out_features : int
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight    = nn.Parameter(torch.empty(out_features, in_features))
        self.bias      = nn.Parameter(torch.empty(out_features))
        self.threshold = nn.Parameter(torch.zeros(out_features))
        self._step     = BinaryStep.apply
        self.ratio     = 1.0          # fraction of non-masked weights (diagnostics)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(max(fan_in, 1))
        nn.init.uniform_(self.bias, -bound, bound)
        with torch.no_grad():
            self.threshold.fill_(0.0)

    def _compute_mask(self) -> torch.Tensor:
        abs_w    = self.weight.detach().abs()                         # (out, in)
        row_mean = abs_w.mean(dim=1, keepdim=True).expand_as(abs_w)  # (out, in)
        thr      = self.threshold.detach().unsqueeze(1).expand_as(abs_w)
        score    = row_mean - thr                                     # (out, in)
        mask     = self._step(score)                                  # (out, in)
        self.ratio = float(mask.sum().item() / mask.numel())
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Clamp threshold to prevent runaway
        self.threshold.data.clamp_(-5.0, 5.0)
        # Reset threshold if too many weights are masked
        if self.ratio <= 0.01:
            with torch.no_grad():
                self.threshold.fill_(0.0)
        mask     = self._compute_mask()                 # (out, in)
        w_masked = self.weight * mask                   # (out, in)
        return F.linear(x, w_masked, self.bias)


# ---------------------------------------------------------------------------
# Local private MLP
# ---------------------------------------------------------------------------

class LocalMLP(nn.Module):
    """Private per-client MLP classifier for FedMedCLIP-Full.

    This module is **never shared** via FedAvg; it stays local to each client
    and is updated jointly with the FAM attention module during training.

    Input features should be L2-normalised image features after FAM gating,
    matching the 'attn_mlp' training branch in the reference code.

    Parameters
    ----------
    feat_dim   : int  — input feature dimension (default 512 for BiomedCLIP)
    hidden_dim : int  — hidden layer dimension (default 512)
    num_classes: int  — number of output classes
    """

    def __init__(
        self,
        feat_dim:    int = 512,
        hidden_dim:  int = 512,
        num_classes: int = 8,
    ) -> None:
        super().__init__()
        self.fc1 = MaskedLinear(feat_dim,   hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = MaskedLinear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = MaskedLinear(hidden_dim, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.fc4 = MaskedLinear(hidden_dim, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)
