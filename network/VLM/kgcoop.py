"""FLiP f-KgCoOp feature constraint, with the common FP32 reduction policy.

Reference: 0-ml/flip ec3a848b46f3c7d0030052f0c8a4401767d8c09f,
flcore/models/clip/KgCoOp.py. The original loss is w * (1 - mean(cos)),
where w=1 and cosine eps=1e-7, after normalizing both feature sets.
"""
import torch
from torch.nn import functional as F


COSINE_EPS = 1e-7


def knowledge_loss_sum(prompt_features, reference_features):
    """Return a QA sum; the trainer normalizes it separately from token CE."""
    with torch.autocast(device_type=prompt_features.device.type, enabled=False):
        prompted = prompt_features.float()
        reference = reference_features.detach().float()
        prompted = prompted / prompted.norm(dim=-1, keepdim=True)
        reference = reference / reference.norm(dim=-1, keepdim=True)
        return (1. - F.cosine_similarity(prompted, reference, dim=-1, eps=COSINE_EPS)).sum()
