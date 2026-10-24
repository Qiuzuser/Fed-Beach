"""Parameter-free TRIP router shared by CLIP and the LLaVA adaptation.

Reference: TRIP/utils/generate_weights_multi.py at 7ddd1e5. Only torch and
scipy are needed; importing this module does not load either foundation model.
"""
import math

import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


def capacity_assignment(distances, lambdas, capacities):
    """Keep the lowest-cost tokens up to each preferred cluster's capacity."""
    costs, preferred = (distances + lambdas.unsqueeze(0)).min(dim=1)
    order = torch.argsort(costs, stable=True)
    assignments = torch.full_like(preferred, -1)
    for cluster in range(distances.shape[1]):
        candidates = order[preferred[order] == cluster][:int(capacities[cluster])]
        assignments[candidates] = cluster
    return assignments


@torch.no_grad()
def cluster_tokens(tokens, experts, capacity=1., seed=0, max_iters=100, eta=1e-4, tol=1e-4, device='cpu'):
    """Official capacity-constrained Lagrangian k-means in FP32, on CPU by default.

    A local RNG gives each image repeatable routing, independent of batches,
    client order and evaluation frequency. Overflow tokens remain unassigned.
    SAM routes 4,096 tokens per image and passes its GPU as ``device``; the
    initial centroids come from the same CPU RNG on every device.
    """
    tokens = tokens.detach().to(device=device, dtype=torch.float32)
    if tokens.ndim != 2 or not 1 <= experts <= len(tokens):
        raise ValueError('TRIP requires at least one token per expert')
    if not torch.isfinite(tokens).all() or not math.isfinite(capacity) or capacity < 1:
        raise ValueError('TRIP tokens must be finite and capacity at least one')
    if max_iters < 1:
        raise ValueError('TRIP clustering requires at least one iteration')
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randperm(len(tokens), generator=generator)[:experts].to(tokens.device)
    centroids = tokens[initial].clone()
    capacities = torch.full((experts,), int((len(tokens) // experts) * capacity), dtype=torch.long,
                            device=tokens.device)
    capacities[:len(tokens) % experts] += 1
    lambdas = torch.zeros(experts, device=tokens.device)
    for _ in range(max_iters):
        distances = torch.cdist(tokens, centroids)
        assignments = capacity_assignment(distances, lambdas, capacities)
        counts = torch.bincount(assignments[assignments >= 0], minlength=experts).float()
        lambdas += eta * (counts - capacities.float())
        updated = torch.zeros_like(centroids)
        for cluster in range(experts):
            selected = tokens[assignments == cluster]
            if len(selected):
                updated[cluster] = selected.mean(dim=0)
            else:
                updated[cluster] = tokens[distances.min(dim=1).values.argmax()]
                lambdas[cluster] = 0.
        if torch.norm(updated - centroids, dim=1).mean() < tol:
            break
        centroids = updated
    return assignments, centroids, counts, lambdas


@torch.no_grad()
def match_experts(centroids, keys, counts):
    """One-to-one Hungarian matching to static keys; normalize retained counts (on CPU)."""
    keys = keys.detach().to(device='cpu', dtype=torch.float32)
    centroids = centroids.detach().to(device='cpu', dtype=torch.float32)
    counts = counts.detach().to(device='cpu', dtype=torch.float32)
    if keys.shape != centroids.shape or not torch.isfinite(keys).all():
        raise ValueError('TRIP keys must be finite and match centroid shape')
    if counts.sum() <= 0:
        raise ValueError('TRIP routing discarded every token')
    costs = -(F.normalize(centroids, dim=-1) @ F.normalize(keys, dim=-1).t())
    rows, columns = linear_sum_assignment(costs.numpy())
    weights = torch.zeros(len(keys), dtype=torch.float32)
    weights[torch.as_tensor(columns)] = counts[torch.as_tensor(rows)] / counts.sum()
    return weights
