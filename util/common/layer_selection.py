"""Released selective-layer code objective, with budget-safe completion.

fed_sel_tune helpers/util.py:294 maximizes sum(score*x) minus lambda times
pairwise binary disagreements. For binary x, (x_i-x_j)^2 == |x_i-x_j|;
linearizing the latter permits the same objective with SciPy/HiGHS MILP.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def choose_layers(scores, budgets, balance):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or min(scores.shape) < 1 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('layer scores must be a finite non-negative client-by-layer matrix')
    n, layers = scores.shape
    if (len(budgets) != n or any(type(b) is not int or not 1 <= b <= layers for b in budgets)
            or not np.isfinite(balance) or balance < 0):
        raise ValueError('invalid layer budgets or agreement penalty')
    ranked = [np.argsort(-row, kind='stable').tolist() for row in scores]
    if balance == 0 or n == 1:
        return [sorted(order[:budget]) for order, budget in zip(ranked, budgets)]
    pairs = [(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(layers)]
    count = n * layers
    c = np.concatenate((-scores.ravel(), np.full(len(pairs), balance)))
    matrix = lil_matrix((n + 2 * len(pairs), len(c)), dtype=np.float64)
    upper = np.zeros(matrix.shape[0])
    for i, budget in enumerate(budgets):
        matrix[i, i * layers:(i + 1) * layers] = 1.
        upper[i] = budget
    for p, (i, j, k) in enumerate(pairs):
        row, z = n + 2 * p, count + p
        matrix[row, i * layers + k], matrix[row, j * layers + k], matrix[row, z] = 1., -1., -1.
        matrix[row + 1, i * layers + k], matrix[row + 1, j * layers + k], matrix[row + 1, z] = -1., 1., -1.
    result = milp(c, integrality=np.r_[np.ones(count), np.zeros(len(pairs))],
                  bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix.tocsr(), -np.inf, upper),
                  options={'mip_rel_gap': 0.})
    if not result.success or result.x is None:
        raise RuntimeError(f'selective-layer optimization failed: {result.message}')
    masks = result.x[:count].reshape(n, layers)
    selected = []
    for i, budget in enumerate(budgets):
        chosen = np.flatnonzero(masks[i] > .5).tolist()
        if len(chosen) > budget:
            raise RuntimeError('layer solver exceeded a client budget')
        # The reference also fills unused budget by local importance. Stop at
        # equality, fixing its >budget off-by-one condition.
        for k in ranked[i]:
            if len(chosen) == budget:
                break
            if k not in chosen:
                chosen.append(k)
        selected.append(sorted(chosen))
    return selected
