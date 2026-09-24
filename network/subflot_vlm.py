"""Original attention/MLP units for the requested structured SubFLOT variant.

No pruning, additional parameters, or neuron permutations. OT is computed on
compact head/neuron-group summaries on the server. See docs/VLM_SubFLOT.md.
"""
import re

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from network.selective_vlm import is_projector


def unit_name(name):
    match = re.fullmatch(r'(model\.layers\.\d+\.(?:self_attn|mlp))\..+', name)
    return match.group(1) if match else None


def unit_names(model):
    return [f'model.layers.{idx}.{part}' for idx in range(len(model.hf_model.model.layers))
            for part in ('self_attn', 'mlp')]


def select_units(model, selected):
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or not set(selected) <= set(unit_names(model)):
        raise ValueError('Invalid SubFLOT original attention/MLP selection')
    for name, p in model.hf_model.named_parameters():
        p.requires_grad_(is_projector(name) or unit_name(name) in selected)
    model._subflot_selected_units = selected


def training_mode(model, selected):
    select_units(model, selected)
    model.set_prompt_training_mode()
    modules = dict(model.hf_model.named_modules())
    for name in selected:
        modules[name].train()
    model.hf_model.model.mm_projector.train()


def candidate_state(model):
    return {n: p.detach().to(device='cpu', copy=True)
            for n, p in model.hf_model.named_parameters() if unit_name(n) or is_projector(n)}


@torch.no_grad()
def load_state(model, state, full=True):
    params = {n: p for n, p in model.hf_model.named_parameters()
              if (unit_name(n) or is_projector(n)) and (full or p.requires_grad)}
    if (not isinstance(state, dict) or state.keys() != params.keys()
            or any(not torch.is_tensor(state[k]) or state[k].shape != p.shape for k, p in params.items())):
        raise ValueError('Invalid SubFLOT candidate/selected parameter state')
    for name, p in params.items():
        p.copy_(state[name].to(p.device))


def _group_norms(weight, groups, axis):
    # Slice BEFORE converting BF16 to FP32, avoiding a full 176M-param MLP
    # conversion merely to obtain 32 scalar norms. All group members are used.
    size = weight.shape[axis]
    if groups < 1 or size < groups:
        raise ValueError('SubFLOT descriptor group count exceeds its dimension')
    edges = np.linspace(0, size, groups + 1, dtype=np.int64)
    return torch.stack([weight.narrow(axis, int(a), int(b - a)).float().norm()
                        for a, b in zip(edges[:-1], edges[1:])]).double().cpu()


@torch.no_grad()
def compact_descriptor(state, unit, num_heads, num_kv_heads, mlp_groups):
    """A head is [||Q_h||, ||K_kv(h)||, ||V_kv(h)||, ||O_h||].

    GQA shares K/V descriptors among their associated Q heads. MLP uses
    matching intermediate-neuron groups for gate/up rows and down columns.
    Norms are FP32, the small cost/transport problem is FP64 on CPU.
    """
    def w(proj):
        value = state[f'{unit}.{proj}.weight']
        if value.ndim != 2:
            raise ValueError('SubFLOT expects original two-dimensional projection weights')
        return value
    if unit.endswith('.self_attn'):
        if (num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads
                or w('q_proj').shape[0] % num_heads
                or w('k_proj').shape[0] % num_kv_heads):
            raise ValueError('Incompatible SubFLOT GQA head layout')
        repeat = num_heads // num_kv_heads
        values = [_group_norms(w('q_proj'), num_heads, 0),
                  _group_norms(w('k_proj'), num_kv_heads, 0).repeat_interleave(repeat),
                  _group_norms(w('v_proj'), num_kv_heads, 0).repeat_interleave(repeat),
                  _group_norms(w('o_proj'), num_heads, 1)]
    else:
        groups = min(mlp_groups, w('gate_proj').shape[0])
        values = [_group_norms(w('gate_proj'), groups, 0),
                  _group_norms(w('up_proj'), groups, 0),
                  _group_norms(w('down_proj'), groups, 1)]
    result = torch.stack(values, dim=1)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Non-finite SubFLOT parameter descriptor')
    return result


def ot_discrepancy(source, target):
    """Released ground metric + exact uniform EMD for equal-size summaries.

    Equal uniform marginals admit a permutation optimum: Hungarian assignment
    is the exact EMD solution, not a Sinkhorn/greedy approximation. Return its
    mean cost (the unnormalized coupling has mass 1). Zero cost is handled
    explicitly instead of the source's division by zero.
    """
    x, y = torch.as_tensor(source, dtype=torch.float64), torch.as_tensor(target, dtype=torch.float64)
    if x.ndim != 2 or x.shape != y.shape or not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('OT descriptors must be matching finite matrices')
    x = x / (x.norm(dim=1, keepdim=True) + 1e-9)
    y = y / (y.norm(dim=1, keepdim=True) + 1e-9)
    cost = (x[:, None] - y[None, :]).square().sum(-1).numpy()
    total = cost.sum()
    if total:
        cost /= total
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean())


def budget_selection(scores, costs, budget, order=None):
    """Exact 0/1 parameter knapsack, grouped by identical module costs.

    A Mistral has only two costs (attention and MLP). For each cost, prefix sums
    of sorted scores are optimal at every cardinality. Combining these groups
    avoids billions of parameter-indexed DP entries and MILP score tolerances.
    Ties maximize used budget, then follow a fixed client-specific ordering.
    """
    n = len(costs)
    values = np.asarray(scores, dtype=np.float64)
    if (values.shape != (n,) or not n or not np.isfinite(values).all() or (values < 0).any()
            or type(budget) is not int or budget < min(costs)
            or any(type(c) is not int or c < 1 for c in costs)):
        raise ValueError('Invalid SubFLOT scores or parameter budget')
    order = list(range(n)) if order is None else list(order)
    if sorted(order) != list(range(n)):
        raise ValueError('SubFLOT tie order must be a permutation')
    priority = {idx: pos for pos, idx in enumerate(order)}
    groups = {}
    for idx, cost in enumerate(costs):
        groups.setdefault(cost, []).append(idx)
    if len(groups) > 2:
        raise ValueError('SubFLOT supports homogeneous Mistral attention/MLP parameter shapes')
    states = [(0, 0., ())]
    for cost, indices in groups.items():
        indices.sort(key=lambda idx: (-values[idx], priority[idx]))
        prefix = np.r_[0., np.cumsum(values[indices])]
        updated = []
        for used, score, chosen in states:
            for count in range(min(len(indices), (budget - used) // cost) + 1):
                updated.append((used + count * cost, score + float(prefix[count]), chosen + tuple(indices[:count])))
        states = updated
    _, _, chosen = max(states, key=lambda s: (s[1], s[0], tuple(-p for p in sorted(priority[i] for i in s[2]))))
    return sorted(chosen)
