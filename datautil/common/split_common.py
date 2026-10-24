"""Shared immutable-file checks and whole-group 70/10/20 allocation."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

SPLITS = ('train', 'validation', 'test')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)

def target_counts(total):
    """Largest remainders using integer arithmetic; ties prefer train, val, test."""
    numerators = np.array([7, 1, 2], dtype=np.int64) * total
    counts = numerators // 10
    for index in np.argsort(-(numerators % 10), kind='stable')[:total - counts.sum()]:
        counts[index] += 1
    if (counts == 0).any():
        raise ValueError('Too few images to populate all three 70/10/20 partitions')
    return counts

def _load_array(path):
    before = path.stat()
    encoded = path.read_bytes()
    array = np.load(io.BytesIO(encoded), allow_pickle=False)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Source changed during audit: {path}')
    digest = hashlib.sha256((str(array.dtype) + ':' + str(array.shape) + ':').encode())
    digest.update(array.tobytes(order='C'))
    return array, {'file_sha256': hashlib.sha256(encoded).hexdigest(),
                   'content_sha256': digest.hexdigest(), 'bytes': before.st_size,
                   'mtime_ns': before.st_mtime_ns}


def assign_patients(local, mapping, seed=0, time_limit=60):
    """Keep whole patients together, balancing image counts and existing strata.

Attempt exact image totals first. If provably infeasible, permit integer/group
deviations, prioritising image totals over the balance of patients and strata.
No test predictions or training results enter this optimisation.
"""
    local = local.drop(columns=['patient_id'], errors='ignore').merge(
        mapping, on='filename', how='left', validate='one_to_one')
    if local.patient_id.isna().any():
        raise ValueError('Missing patient identity')
    patients = sorted(local.patient_id.unique(), key=lambda p: hashlib.sha256(f'{seed}:{p}'.encode()).hexdigest())
    features = pd.crosstab(local.patient_id, local.stratum).reindex(patients).astype(float)
    features.insert(0, 'patient_count', 1.)
    features.insert(0, 'image_count', local.groupby('patient_id').size().reindex(patients).astype(float))
    values = features.to_numpy()
    groups, feature_count = values.shape
    targets = target_counts(len(local)).astype(float)
    expected = np.array([.7, .1, .2])[:, None] * values.sum(axis=0)[None, :]
    expected[:, 0] = targets
    variable_count = groups * 3 + feature_count * 3 * 2
    matrix = lil_matrix((groups + 3 + 3 * feature_count, variable_count), dtype=float)
    lower = np.zeros(matrix.shape[0])
    upper = np.zeros(matrix.shape[0])
    for g in range(groups):
        matrix[g, 3 * g:3 * g + 3] = 1.
        lower[g] = upper[g] = 1.
    for s in range(3):
        matrix[groups + s, s:groups * 3:3] = 1.
        lower[groups + s], upper[groups + s] = 1., np.inf
        for f in range(feature_count):
            row = groups + 3 + s * feature_count + f
            matrix[row, s:groups * 3:3] = values[:, f]
            offset = groups * 3 + 2 * (s * feature_count + f)
            matrix[row, offset:offset + 2] = [1., -1.]
            lower[row] = upper[row] = expected[s, f]
    costs = np.zeros(variable_count)
    for s in range(3):
        for f in range(feature_count):
            offset = groups * 3 + 2 * (s * feature_count + f)
            # A single image-count deviation outweighs all other balance terms.
            costs[offset:offset + 2] = 10 * len(local) if f == 0 else 1.
    # Seeded deterministic tie-breaking, much smaller than a one-unit imbalance.
    costs[:groups * 3] = np.random.default_rng(seed).random(groups * 3) * 1e-6
    integrality = np.zeros(variable_count)
    integrality[:groups * 3] = 1
    limits = np.full(variable_count, np.inf)
    limits[:groups * 3] = 1.
    exact_limits = limits.copy()
    for s in range(3):
        offset = groups * 3 + 2 * s * feature_count
        exact_limits[offset:offset + 2] = 0.
    constraint = LinearConstraint(matrix.tocsr(), lower, upper)

    def solve(bounds):
        return milp(costs, integrality=integrality,
                    bounds=Bounds(np.zeros(variable_count), bounds), constraints=constraint,
                    options={'time_limit': time_limit, 'mip_rel_gap': 0.})

    result = solve(exact_limits)
    relaxed = result.status == 2  # Only proven infeasibility permits relaxed totals.
    if relaxed:
        result = solve(limits)
    if result.x is None or result.status not in (0, 1):
        raise ValueError(f'No feasible patient assignment: {result.message}')
    chosen = np.rint(result.x[:groups * 3]).astype(int).reshape(groups, 3)
    if not np.all(chosen.sum(axis=1) == 1):
        raise ValueError('Solver did not produce integral patient assignments')
    by_patient = {p: SPLITS[int(row.argmax())] for p, row in zip(patients, chosen)}
    local['split'] = local.patient_id.map(by_patient)
    actual = np.array([int(local.split.eq(s).sum()) for s in SPLITS])
    if (actual == 0).any() or (not relaxed and not np.array_equal(actual, targets)):
        raise ValueError('Patient assignment failed count checks')
    return local, {
        'solver': 'scipy.optimize.milp/HiGHS', 'scipy_version': scipy.__version__,
        'status': int(result.status), 'message': result.message,
        'optimal': result.status == 0, 'exact_counts_infeasible': relaxed,
        'target_images': dict(zip(SPLITS, targets.astype(int).tolist())),
        'actual_images': dict(zip(SPLITS, actual.tolist())),
        'image_count_deviation': dict(zip(SPLITS, (actual - targets).astype(int).tolist())),
    }
