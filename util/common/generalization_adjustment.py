"""Released FedDG-GA aggregation update, generalized from 3 to M sources.

Reference: MediaBrain-SJTU/FedDG-GA 8d03a24, utils/weight_adjust.py.
The released accuracy branch uses raw after-before gaps, without centering.
"""
import math
import numpy as np


def adjust_ga_weights(weights, before, after, step_size):
    clients = list(weights)
    if not clients or set(before) != set(clients) or set(after) != set(clients):
        raise ValueError('GA feedback must cover exactly the visible clients')
    values = np.asarray([weights[c] for c in clients], dtype=np.float64)
    pre = np.asarray([before[c] for c in clients], dtype=np.float64)
    post = np.asarray([after[c] for c in clients], dtype=np.float64)
    if (not np.isfinite(values).all() or not np.isfinite(pre).all() or not np.isfinite(post).all()
            or not math.isfinite(step_size) or step_size < 0
            or (values < 0).any() or not np.isclose(values.sum(),1.)):
        raise ValueError('GA requires finite scores, nonnegative step, and normalized weights')
    gap = post-pre
    scale = float(np.max(np.abs(gap)))
    if scale == 0 or step_size == 0:
        return dict(weights)
    result = np.clip(values-gap/scale*step_size/len(clients),0.,1.)
    if result.sum() == 0:
        return dict(weights)
    result /= result.sum()
    return {c:float(result[i]) for i,c in enumerate(clients)}


def ga_step(base_step, round_idx, rounds):
    # Preserve the published zero-based loop's (i-1) indexing; no extra round.
    if rounds < 1 or not 0 <= round_idx < rounds:
        raise ValueError('Invalid GA round index')
    return base_step-(round_idx-1)*base_step/rounds
