"""FedPHA's released reduced-SVD projection and normalized pull/push losses.

Reference: CYFang6/FedPHA, 316004f77b98673c474c0282d19075f64c4a0c12,
trainers/GL_SVDMSE.py (compute_null_space and forward_backward).
"""
import torch
from torch.nn import functional as F


def projected_local_prompt(global_prompt, local_prompt, ratio):
    """Keep the author's reduced V and rank-based cutoff, including its gradient.

    Reassociate Pl @ (V2 @ V2.T) to avoid a 4096x4096 temporary. This is the
    same projection, not a full null-space completion or detached teacher.
    """
    with torch.autocast(device_type=global_prompt.device.type, enabled=False):
        matrix = global_prompt.reshape(-1, global_prompt.shape[-1]).float()
        try:
            _, singular_values, vectors = torch.svd(matrix)
        except RuntimeError:
            # Match the released GPU -> CPU retry without detaching autograd.
            _, singular_values, vectors = torch.svd(matrix.cpu())
            vectors = vectors.to(matrix.device)
        cutoff = int(singular_values.shape[0] * (1 - ratio))
        basis = vectors[:, cutoff:]
        local = local_prompt.reshape(-1, local_prompt.shape[-1]).float()
        return ((local @ basis) @ basis.T).reshape_as(local_prompt)


def alignment_sums(global_features, local_features, projected_features, alpha):
    """Return QA sums; pull averages hidden dimensions as F.mse_loss does.

    The caller divides by the QA count, separately from answer-token CE.
    All three branches, including the SVD-derived branch, receive gradients.
    """
    with torch.autocast(device_type=local_features.device.type, enabled=False):
        global_features = F.normalize(global_features.float(), dim=-1)
        local_features = F.normalize(local_features.float(), dim=-1)
        projected_features = F.normalize(projected_features.float(), dim=-1)
        pull = (local_features - projected_features).square().mean(dim=-1).sum()
        push = F.relu(alpha - torch.norm(local_features - global_features, dim=-1)).sum()
        return pull, push
