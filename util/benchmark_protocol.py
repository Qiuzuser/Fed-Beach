"""Shared validation-only model selection and early stopping."""

import math


PROTOCOL_VERSION = 3


def update_selection(x_val, best_x_val, early_stop_ref, bad_evaluations,
                     min_delta):
    """Save every strict maximum; accumulate small gains for patience resets.

    Only validation X belongs here. Test G/P/U/O must never select a round.
    """
    if not math.isfinite(x_val):
        raise ValueError('validation X must be finite')
    if min_delta < 0:
        raise ValueError('min_delta must be non-negative')
    improved = best_x_val is None or x_val > best_x_val
    if improved:
        best_x_val = x_val
    if early_stop_ref is None or x_val > early_stop_ref + min_delta:
        early_stop_ref = x_val
        bad_evaluations = 0
    else:
        bad_evaluations += 1
    return best_x_val, early_stop_ref, bad_evaluations, improved
