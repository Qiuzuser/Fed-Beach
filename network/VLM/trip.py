"""TRIP's released frozen-teacher soft-target CE, adapted to answer/EOS logits."""
import torch
from torch.nn import functional as F


def reference_cross_entropy_sum(logits, reference_logits):
    """Official CustomCLIP.forward, T=1: sum(-p_reference * log p_prompt).

    This has the same student gradient as KL(reference || prompt); retaining
    teacher entropy also preserves the released implementation's loss value.
    """
    if logits.shape != reference_logits.shape:
        raise ValueError('TRIP student/reference vocabulary logits must align')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        probabilities=F.softmax(reference_logits.detach().float(),dim=-1)
        return -(probabilities*F.log_softmax(logits.float(),dim=-1)).sum()
