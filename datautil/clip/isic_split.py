"""Audited lesion/content-disjoint Fed-ISIC2019 membership (no torch dependency).

Original Parquet files are immutable. The fixed CSV membership, not the training
seed or the original train/test column, determines every experiment's partition.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


LEGACY_PROTOCOL = 'isic2019_lesion_content_70_10_20_v1'
PROTOCOL = 'isic2019_lesion_content_70_10_20_v2'
DEFAULT_DIRECTORY = 'splits/lesion_70_10_20_seed0_v2'
SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([.7, .1, .2])
CLASSES = ('MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC')
METADATA = 'source_metadata/ISIC_2019_Training_Metadata.csv'
GROUND_TRUTH = 'source_metadata/ISIC_2019_Training_GroundTruth.csv'
SOURCE_URLS = {
    METADATA: 'https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv',
    GROUND_TRUTH: 'https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_GroundTruth.csv',
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def _image_hashes(image):
    encoded = image['bytes']
    with Image.open(io.BytesIO(encoded)) as decoded:
        decoded.load()
        rgb = decoded.convert('RGB')
        shape = f'{rgb.width}x{rgb.height}:RGB:'.encode()
        return (hashlib.sha256(encoded).hexdigest(),
                hashlib.sha256(shape + rgb.tobytes()).hexdigest())


def audit_sources(root, workers=4):
    """Decode every raw image and check its label against official one-hot GT."""
    root = Path(root)
    if workers < 1:
        raise ValueError('workers must be positive')
    names = [f'data/{s}-00000-of-00001.parquet' for s in ('train', 'test')]
    sources = {}
    for name in [*names, METADATA, GROUND_TRUTH]:
        path = root / name
        sources[name] = {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
        if name in SOURCE_URLS:
            sources[name]['url'] = SOURCE_URLS[name]
    download = root / 'download_manifest.json'
    if download.exists():
        pinned = json.loads(download.read_text())
        expected = {f['path']: f['sha256'] for f in pinned['files']}
        if pinned['status'] != 'complete' or any(
                sources[name]['sha256'] != expected[name] for name in names):
            raise ValueError('Raw Parquet does not match its pinned download manifest')

    metadata = pd.read_csv(root / METADATA).set_index('image', verify_integrity=True)
    truth = pd.read_csv(root / GROUND_TRUTH).set_index('image', verify_integrity=True)
    frames = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, name in zip(('train', 'test'), names):
            raw = pd.read_parquet(root / name)
            frame = raw[['center', 'label']].copy()
            frame['source_split'] = split
            frame['source_row'] = np.arange(len(raw))
            frame['image_id'] = raw.image.map(lambda image: Path(image['path']).stem)
            frame['path'] = raw.image.map(lambda image: image['path'])
            frame['lesion_id'] = metadata.loc[frame.image_id, 'lesion_id'].to_numpy()
            if frame.lesion_id.isna().any() or frame.lesion_id.eq('').any():
                raise ValueError('Missing lesion IDs: cannot claim lesion-disjoint splits')
            annotation = truth.loc[frame.image_id, [*CLASSES, 'UNK']].to_numpy()
            if not (np.isin(annotation, (0, 1)).all()
                    and (annotation.sum(axis=1) == 1).all()
                    and (annotation[:, -1] == 0).all()):
                raise ValueError('Unexpected or unknown official diagnosis')
            frame['official_label'] = annotation[:, :-1].argmax(axis=1)
            hashes = []
            for start in range(0, len(raw), 1024):
                hashes.extend(pool.map(_image_hashes, raw.image.iloc[start:start + 1024]))
            frame['encoded_sha256'], frame['rgb_sha256'] = zip(*hashes)
            frames.append(frame)
            print(f'Audited {split}: {len(frame):,} decoded images', flush=True)
    frame = pd.concat(frames, ignore_index=True)
    if (not frame.image_id.is_unique or not frame.label.isin(range(8)).all()
            or not frame.center.isin(range(6)).all()):
        raise ValueError('Invalid image IDs, client IDs or labels')
    return frame, sources


def clean_records(frame):
    """Connect lesions AND image duplicates before exclusion and deduplication.

    Entire cross-client or diagnosis-conflicted components are excluded first.
    In retained components, the lexicographically first image ID represents each
    exact RGB content; different photos of the same lesion remain available.
    """
    frame = frame.sort_values('image_id').reset_index(drop=True).copy()
    if frame.empty or not frame.image_id.is_unique:
        raise ValueError('Expected nonempty, unique image IDs')
    for column in ('lesion_id', 'encoded_sha256', 'rgb_sha256'):
        if frame[column].isna().any() or frame[column].eq('').any():
            raise ValueError(f'Missing {column}')
    parent = list(range(len(frame)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for column in ('lesion_id', 'encoded_sha256', 'rgb_sha256'):
        for indices in frame.groupby(column, sort=True).indices.values():
            first = int(indices[0])
            for index in indices[1:]:
                parent[find(int(index))] = find(first)
    frame['group_id'] = [find(i) for i in range(len(frame))]
    names = frame.groupby('group_id').image_id.min()
    frame['group_id'] = frame.group_id.map(names)
    frame['status'] = 'retained'
    frame['reason'] = ''
    frame['representative_id'] = ''
    frame['cross_client'] = False
    frame['label_conflict'] = False
    for _, group in frame.groupby('group_id', sort=True):
        cross_client = group.center.nunique() > 1
        labels = set(group.label) | set(group.official_label)
        conflict = len(labels) > 1
        frame.loc[group.index, 'cross_client'] = cross_client
        frame.loc[group.index, 'label_conflict'] = conflict
        if cross_client or conflict:
            frame.loc[group.index, 'status'] = 'excluded'
            frame.loc[group.index, 'reason'] = '+'.join(
                name for name, yes in [('cross_client_group', cross_client),
                                      ('unresolved_label_conflict', conflict)] if yes)
    eligible = frame[frame.status == 'retained']
    for _, group in eligible.groupby('rgb_sha256', sort=True):
        representative = group.image_id.min()
        frame.loc[group.index, 'representative_id'] = representative
        redundant = group.index[group.image_id != representative]
        frame.loc[redundant, 'status'] = 'deduplicated'
        frame.loc[redundant, 'reason'] = 'identical_rgb_content'
    retained = frame[frame.status == 'retained'].copy()
    return retained, frame


def _target_counts(total):
    exact = total * RATIOS
    counts = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - counts), kind='stable')[:total - counts.sum()]:
        counts[index] += 1
    return counts


def _balance_group_sizes(types, allocation):
    """Balance photos-per-group within a class without changing its split totals.

    Fixing class image/group counts first makes each class an independent small
    problem, instead of asking one large MILP to break all distribution ties.
    """
    types = types.reset_index(drop=True)
    count = len(types)
    ideal = types['count'].to_numpy()[:, None] * RATIOS
    lower = np.concatenate([np.maximum(0, np.floor(ideal) - 1).ravel(), np.zeros(3 * count)])
    upper = np.concatenate([np.minimum(types['count'].to_numpy()[:, None],
                                      np.ceil(ideal) + 1).ravel(), np.full(3 * count, np.inf)])
    rows, lbs, ubs = [], [], []

    def add(coefficients, lb=-np.inf, ub=np.inf):
        rows.append(coefficients)
        lbs.append(lb)
        ubs.append(ub)

    for index, item in types.iterrows():
        add({3 * index + s: 1 for s in range(3)}, item['count'], item['count'])
        for split in range(3):
            x = 3 * index + split
            deviation = 3 * count + x
            add({x: 1, deviation: -1}, ub=ideal[index, split])
            add({x: 1, deviation: 1}, lb=ideal[index, split])
    image_totals = allocation.T @ types['size'].to_numpy()
    group_totals = allocation.sum(axis=0)
    for split in range(3):
        add({3 * index + split: int(item['size']) for index, item in types.iterrows()},
            image_totals[split], image_totals[split])
        add({3 * index + split: 1 for index in range(count)}, group_totals[split], group_totals[split])
    rr, cc, vv = [], [], []
    for i, row in enumerate(rows):
        for j, value in row.items():
            rr.append(i)
            cc.append(j)
            vv.append(value)
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(rows), 6 * count)).tocsc()
    result = milp(np.concatenate([np.zeros(3 * count), np.ones(3 * count)]),
                  integrality=np.concatenate([np.ones(3 * count), np.zeros(3 * count)]),
                  bounds=Bounds(lower, upper), constraints=LinearConstraint(matrix, lbs, ubs),
                  options={'time_limit': 60, 'mip_rel_gap': 0})
    if not result.success:
        raise ValueError(f'Cannot balance group sizes within a class: {result.message}')
    return np.rint(result.x[:3 * count]).astype(int).reshape(count, 3), float(result.fun)


def _allocate_client(local, seed):
    """Integer allocation of group SIZE COUNTS, then deterministic membership.

    First fit BOTH total image and independent-group proportions. Then balance
    class image/group counts, then photos-per-group within each class while
    preserving those counts. No model predictions enter splitting.
    Compressing equal-sized same-class groups keeps the integer problem small.
    """
    groups = local.groupby(['label', 'group_id'], sort=True).size().rename('size').reset_index()
    types = groups.groupby(['label', 'size'], sort=True).size().rename('count').reset_index()
    labels = sorted(int(k) for k in groups.label.unique())
    n_x = 3 * len(types)
    n_images, n_groups = len(local), len(groups)
    # Bound each class x photos-per-group stratum near its 70/10/20 quota.
    # One group beyond floor/ceil permits integer/class-coverage compromises
    # while preventing a large stratum being concentrated in one partition.
    stratum_targets = types['count'].to_numpy()[:, None] * RATIOS
    lower = np.maximum(0, np.floor(stratum_targets) - 1).ravel().tolist()
    upper = np.minimum(types['count'].to_numpy()[:, None],
                       np.ceil(stratum_targets) + 1).ravel().tolist()
    integrality = [1] * n_x
    rows, lbs, ubs = [], [], []
    total_objective, balance_objective = {}, {}

    def constraint(coefficients, lb=-np.inf, ub=np.inf):
        rows.append(coefficients)
        lbs.append(lb)
        ubs.append(ub)

    def absolute_error(coefficients, target, objective, weight):
        deviation = len(lower)
        lower.append(0.)
        upper.append(np.inf)
        integrality.append(0)
        constraint({**coefficients, deviation: -1}, ub=target)
        constraint({**coefficients, deviation: 1}, lb=target)
        objective[deviation] = weight

    for index, item in types.iterrows():
        constraint({3 * index + s: 1 for s in range(3)}, item['count'], item['count'])
    image_targets = _target_counts(n_images)
    group_targets = _target_counts(n_groups)
    for split in range(3):
        image_counts = {3 * index + split: int(item['size']) for index, item in types.iterrows()}
        group_counts = {3 * index + split: 1 for index in range(len(types))}
        # Integer scaling of |image error|/N + |group error|/M avoids tiny
        # coefficients in the first MILP; each kind of proportion has equal weight.
        absolute_error(image_counts, image_targets[split], total_objective, n_groups)
        absolute_error(group_counts, group_targets[split], total_objective, n_images)
        constraint(group_counts, lb=1)
    rare = []
    for label in labels:
        selected_types = types[types.label == label]
        class_groups = int(selected_types['count'].sum())
        class_images = int((local.label == label).sum())
        # A single independent lesion stays in train. Two populate train/test.
        # At least three populate all splits. These rules precede ratio fitting.
        required = (0, 1, 2) if class_groups >= 3 else (0, 2) if class_groups == 2 else (0,)
        if class_groups < 3:
            rare.append({'label': label, 'class': CLASSES[label], 'groups': class_groups,
                         'images': class_images, 'required_splits': [SPLITS[s] for s in required]})
        for split in range(3):
            group_counts = {3 * index + split: 1 for index in selected_types.index}
            if split in required:
                constraint(group_counts, lb=1)
            image_counts = {3 * index + split: int(item['size']) for index, item in selected_types.iterrows()}
            # Equal-weight image/group proportion errors, macro over classes.
            absolute_error(image_counts, class_images * RATIOS[split], balance_objective,
                           1 / (2 * len(labels) * class_images))
            absolute_error(group_counts, class_groups * RATIOS[split], balance_objective,
                           1 / (2 * len(labels) * class_groups))

    def solve(objective, relative_gap=0):
        n_variables = len(lower)
        weights = np.zeros(n_variables)
        for index, value in objective.items():
            weights[index] = value
        rr, cc, vv = [], [], []
        for row_index, coefficients in enumerate(rows):
            for column, value in coefficients.items():
                rr.append(row_index)
                cc.append(column)
                vv.append(value)
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(rows), n_variables)).tocsc()
        result = milp(weights, integrality=integrality, bounds=Bounds(lower, upper),
                      constraints=LinearConstraint(matrix, lbs, ubs),
                      options={'time_limit': 120, 'mip_rel_gap': relative_gap})
        if not result.success:
            raise ValueError(f'Cannot establish the requested allocation tolerance: {result.message}; '
                             f'gap={getattr(result, "mip_gap", None)}')
        return result

    first = solve(total_objective)
    minimum_joint_deviation = int(round(first.fun))
    constraint(total_objective, ub=minimum_joint_deviation + 1e-7)
    second = solve(balance_objective, relative_gap=1e-4)
    if not np.allclose(second.x[:n_x], np.rint(second.x[:n_x]), atol=1e-5, rtol=0):
        raise ValueError('Non-integral group allocation')
    allocations = np.rint(second.x[:n_x]).astype(int).reshape(-1, 3)
    size_objective = 0.
    for _, selected_types in types.groupby('label', sort=True):
        indices = selected_types.index.to_numpy()
        allocations[indices], size_error = _balance_group_sizes(selected_types, allocations[indices])
        size_objective += size_error / (len(labels) * int(selected_types['count'].sum()))
    mapping = {}
    for index, item in types.iterrows():
        identifiers = groups.loc[(groups.label == item.label) & (groups['size'] == item['size']), 'group_id']
        ordered = sorted(identifiers, key=lambda gid: hashlib.sha256(f'{seed}:{gid}'.encode()).hexdigest())
        offset = 0
        for split, count in zip(SPLITS, allocations[index]):
            mapping.update({gid: split for gid in ordered[offset:offset + count]})
            offset += count
        if offset != len(ordered):
            raise ValueError('Non-integral/incomplete group assignment')
    actual_images = allocations.T @ types['size'].to_numpy()
    actual_groups = allocations.sum(axis=0)
    return mapping, {'target_image_counts': dict(zip(SPLITS, map(int, image_targets))),
                     'target_group_counts': dict(zip(SPLITS, map(int, group_targets))),
                     'total_absolute_image_deviation': int(abs(actual_images - image_targets).sum()),
                     'total_absolute_group_deviation': int(abs(actual_groups - group_targets).sum()),
                     'minimum_joint_proportion_error': minimum_joint_deviation / (n_images * n_groups),
                     'balanced_distribution_objective': float(second.fun),
                     'within_class_group_size_proportion_error': float(size_objective),
                     'balance_solver_relative_gap': float(second.mip_gap),
                     'stratum_quota_bounds': 'floor(ideal)-1 <= groups <= ceil(ideal)+1, clipped to [0,stratum_size]',
                     'rare_classes': rare}


def assign_groups(retained, seed=0):
    result = retained.copy()
    allocation = {}
    mapping = {}
    for center, local in retained.groupby('center', sort=True):
        current, details = _allocate_client(local, seed)
        mapping.update(current)
        allocation[str(int(center))] = details
        print(f'Allocated C{center}: {len(local):,} images, '
              f'image deviation={details["total_absolute_image_deviation"]}, '
              f'group deviation={details["total_absolute_group_deviation"]}', flush=True)
    result['split'] = result.group_id.map(mapping)
    result = result.sort_values(['center', 'image_id']).reset_index(drop=True)
    validate_assignments(result)
    return result, allocation


def validate_assignments(frame):
    if frame.empty or not frame.image_id.is_unique:
        raise ValueError('Assignments must contain unique image IDs')
    if frame[['source_split', 'source_row']].duplicated().any():
        raise ValueError('A source row occurs twice')
    if frame.split.isna().any() or set(frame.split) != set(SPLITS):
        raise ValueError('Expected train, validation, test partitions')
    if not frame.label.eq(frame.official_label).all():
        raise ValueError('Unresolved official annotation mismatch')
    for column in ('group_id', 'lesion_id', 'encoded_sha256', 'rgb_sha256'):
        if frame[column].isna().any():
            raise ValueError(f'Missing {column}')
        if (frame.groupby(column).split.nunique() > 1).any():
            raise ValueError(f'{column} leakage across splits')
        if (frame.groupby(column).center.nunique() > 1).any():
            raise ValueError(f'{column} leakage across clients')
    for column in ('encoded_sha256', 'rgb_sha256'):
        if not frame[column].is_unique:
            raise ValueError(f'Duplicate content remains: {column}')
    for center, local in frame.groupby('center'):
        if set(local.split) != set(SPLITS):
            raise ValueError(f'Client {center} has an empty split')
        if set(local.label) != set(local.loc[local.split == 'train', 'label']):
            raise ValueError(f'Client {center} has a class missing from training')


def prepare_split(root, output=None, seed=0, workers=4):
    root = Path(root)
    output = Path(output) if output else root / DEFAULT_DIRECTORY
    if (output / 'manifest.json').exists():
        raise FileExistsError(f'An immutable split already exists: {output}; use --verify-only or a new --output')
    frame, sources = audit_sources(root, workers)
    retained, inventory = clean_records(frame)
    assignments, allocation = assign_groups(retained, seed)
    inventory['split'] = inventory.image_id.map(assignments.set_index('image_id').split).fillna('')
    excluded = inventory[inventory.status != 'retained'].copy()
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}

    def csv(name, data):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        data.to_csv(temporary, index=False)
        temporary.replace(path)
        artifacts[name] = sha256_file(path)

    csv('assignments.csv', assignments)
    csv('excluded.csv', excluded)
    csv('inventory.csv', inventory)
    counts = {}
    for center, local in assignments.groupby('center', sort=True):
        current = {'total': len(local), 'lesions': int(local.lesion_id.nunique()),
                   'groups': int(local.group_id.nunique()), 'splits': {}}
        for split in SPLITS:
            subset = local[local.split == split]
            group_sizes = subset.groupby('group_id').size()
            csv(f'client_{center}/{split}.csv', subset)
            current['splits'][split] = {
                'images': len(subset), 'fraction': len(subset) / len(local),
                'groups': int(subset.group_id.nunique()),
                'group_fraction': len(group_sizes) / current['groups'],
                'mean_images_per_group': float(group_sizes.mean()),
                'singleton_group_fraction': float(group_sizes.eq(1).mean()),
                'group_size_counts': {str(int(size)): int(count)
                                      for size, count in group_sizes.value_counts().sort_index().items()},
                'class_counts': {name: int((subset.label == k).sum()) for k, name in enumerate(CLASSES)},
                'class_group_counts': {name: int(subset.loc[subset.label == k, 'group_id'].nunique())
                                       for k, name in enumerate(CLASSES)},
            }
        counts[str(int(center))] = current
    flagged = inventory[inventory.status == 'excluded']
    manifest = {
        'protocol': PROTOCOL, 'status': 'complete', 'split_seed': int(seed),
        'target_ratios': dict(zip(SPLITS, RATIOS.tolist())),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_files': sources, 'artifact_sha256': artifacts,
        'assignments_sha256': artifacts['assignments.csv'],
        'class_mapping': dict(enumerate(CLASSES)),
        'rules': {
            'grouping': 'connected components of lesion_id, encoded_sha256 and RGB SHA256 including shape',
            'cross_client': 'exclude entire connected component globally, before all leave-one-client-out folds',
            'label_conflict': 'compare HF labels with official ISIC 2019 GroundTruth; exclude unresolved whole components',
            'deduplication': 'after group exclusions, retain smallest image_id for each RGB content',
            'allocation': 'integer allocation within class-by-group-size floor/ceil quotas with one-group slack: (1) minimize equally weighted total image/group proportion errors; (2) minimize mean per-class image/group proportion errors, relative MIP gap <=1e-4; (3) independently minimize group-size distribution error within each class with its split image/group counts fixed',
            'rare_classes': '1 group: train only; 2 groups: train/test; >=3 groups: cover all three splits',
            'unseen_client': 'all retained images from the held-out client, union of its three fixed splits',
            'scope': 'lesion-level isolation; patient IDs and non-exact near-duplicate detection are unavailable',
        },
        'implementation': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                           'module_sha256': sha256_file(__file__)},
        'audit': {
            'raw_images': len(frame), 'raw_lesions': int(frame.lesion_id.nunique()),
            'official_label_mismatches': int(frame.label.ne(frame.official_label).sum()),
            'excluded_group_images': len(flagged),
            'cross_client_groups': int(inventory.loc[inventory.cross_client, 'group_id'].nunique()),
            'cross_client_images': int(inventory.cross_client.sum()),
            'label_conflict_groups': int(inventory.loc[inventory.label_conflict, 'group_id'].nunique()),
            'label_conflict_images': int(inventory.label_conflict.sum()),
            'deduplicated_extra_images': int((inventory.status == 'deduplicated').sum()),
            'retained_images': len(assignments), 'retained_lesions': int(assignments.lesion_id.nunique()),
            'retained_groups': int(assignments.group_id.nunique()),
            'lesion_overlap_across_splits': 0, 'group_overlap_across_splits': 0,
            'rgb_overlap_across_splits': 0, 'group_overlap_across_clients': 0,
        },
        'clients': counts, 'allocation': allocation,
    }
    if len(frame) != len(assignments) + len(excluded):
        raise ValueError('Cleanup accounting is incomplete')
    write_json(output / 'manifest.json', manifest)
    return assignments, manifest


def load_split(root, directory=None):
    root = Path(root)
    directory = Path(directory) if directory else root / DEFAULT_DIRECTORY
    path = directory / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError(f'Prepare the audited ISIC split first: {path}; '
                                'run tools/clip/prepare_isic2019_split.py --root DATASET_ROOT')
    manifest = json.loads(path.read_text())
    if manifest['protocol'] not in (LEGACY_PROTOCOL, PROTOCOL) or manifest['status'] != 'complete':
        raise ValueError('Unsupported or incomplete ISIC split protocol')
    for name, expected in manifest['source_files'].items():
        if sha256_file(root / name) != expected['sha256']:
            raise ValueError(f'ISIC source checksum mismatch: {name}')
    for name, expected in manifest['artifact_sha256'].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f'ISIC split checksum mismatch: {name}')
    if manifest['assignments_sha256'] != manifest['artifact_sha256']['assignments.csv']:
        raise ValueError('Inconsistent ISIC membership fingerprint')
    assignments = pd.read_csv(directory / 'assignments.csv')
    validate_assignments(assignments)
    if len(assignments) != manifest['audit']['retained_images']:
        raise ValueError('ISIC split count mismatch')
    return assignments, manifest, path
