"""Fixed GDR membership with patient and exact-content connected components.

DGDR distributes train/crossval lists, not their generator. This is a new 7:1:2
protocol; its RNG and seed are project choices, not attributed to the paper.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd
from PIL import Image

from util.clip.protocol import GDR_CLIENTS, GDR_CLASS_CODES, sha256_file, json_write

LEGACY_PROTOCOL = 'gdr_deepdr_patient_other_image_70_10_20_v1'
PROTOCOL = 'gdr_patient_content_70_10_20_v2'
DEFAULT_DIRECTORY = 'splits/patient_content_70_10_20_seed0_v2'
SPLITS = ('train', 'validation', 'test')
PATIENT_PATTERNS = {'DEEPDR': r'(\d+)_[lr]\d+', 'RLDR': r'(\d+)_(?:left|right)'}
SPLIT_UNITS = {d: 'patient_content' if d in PATIENT_PATTERNS else 'content' for d in GDR_CLIENTS}
HASH_COLUMNS = ('file_sha256', 'rgb_sha256')
CONTENT_COLUMNS = (*HASH_COLUMNS, 'image_bytes', 'width', 'height')
ALLOCATION = ('per_domain_sorted_components; SHA256(seed:domain)[:8]_little_endian; '
              'numpy_PCG64_permutation; nearest_cumulative_image_boundaries_to_'
              'floor(0.7*N)_and_floor(0.7*N)+floor(0.1*N); earlier_boundary_on_ties')
RETENTION_POLICY = {
    'images': 'keep_all_original_images',
    'duplicates': 'bind_file_or_decoded_RGB_duplicates_to_one_component',
    'label_conflicts': 'retain_original_labels_and_bind_identical_content_to_one_component',
    'rare_classes': 'retain_without_resampling_or_class_stratification',
    'cross_domain_duplicates': 'reject_to_prevent_leave_one_domain_out_leakage',
}
SOURCE_TREE = '10f339748de69bd2f4b1bec49858eef95082679c'
REPOSITORY = 'https://github.com/chehx/DGDR'
POLICY_NOTE = (
    'DGDR publishes fixed image/label lists without their generating script. '
    'DEEPDR uses verified patient IDs; RLDR uses retained numeric left/right patient IDs. '
    'Patient links and exact file/RGB duplicates form indivisible connected components. '
    'All images and original labels, including conflicts, are retained by user request. '
    'The four other domains have no certified complete patient mapping. '
    'This seeded group allocation is a project protocol, not the unpublished official RNG.'
)


def image_root(data_root):
    root = Path(data_root).resolve()
    if (root/'FundusDG_mini').is_dir():
        return root/'FundusDG_mini'
    if root.name == 'FundusDG_mini' and (root/'splits').is_dir():
        return root
    raise FileNotFoundError(f'Expected FedGDR/FundusDG_mini under {root}')


def split_directory(data_root, split_dir=None):
    if split_dir is not None:
        return Path(split_dir).resolve()
    images = image_root(data_root)
    return images.parent/DEFAULT_DIRECTORY


def read_sources(data_root):
    """Read only the six domains in the official membership, preserving provenance."""
    root = image_root(data_root)
    rows, sources = [], {}
    for client, domain in enumerate(GDR_CLIENTS):
        for split in ('train', 'crossval'):
            name = f'splits/{domain}_{split}.txt'
            source = root/name
            sources[name] = sha256_file(source)
            for number, line in enumerate(source.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.strip().rsplit(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f'Invalid source record: {source}:{number}')
                path, value = parts
                label = int(value)
                relative = PurePosixPath(path)
                if (relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 3
                        or relative.parts[0] != domain or label not in range(5)
                        or relative.parts[1] != GDR_CLASS_CODES[label]):
                    raise ValueError(f'Invalid path/label: {source}:{number}')
                if not (root/path).is_file():
                    raise FileNotFoundError(root/path)
                patient = ''
                if domain in PATIENT_PATTERNS:
                    match = re.fullmatch(PATIENT_PATTERNS[domain], relative.stem)
                    if not match:
                        raise ValueError(f'Unrecognized {domain} patient/image ID: {path}')
                    patient = match[1]
                rows.append(dict(center=client, domain=domain, image_id=path, path=path,
                                 label=label, source_split=split, source_row=number,
                                 patient_id=patient,
                                 group_id=f'{domain}/patient/{patient}' if patient else path,
                                 split_unit=SPLIT_UNITS[domain]))
    frame = pd.DataFrame(rows).sort_values('path').reset_index(drop=True)
    if frame.empty or not frame.path.is_unique:
        raise ValueError('Duplicate image paths within/across official train/crossval lists')
    deepdr = frame[frame.domain == 'DEEPDR']
    for patient, group in deepdr.groupby('patient_id'):
        if len(group) != 4 or group.source_split.nunique() != 1:
            raise ValueError(f'DEEPDR patient {patient}: incomplete or mixed official membership')
    return frame, sources


def _image_hashes(path):
    encoded = path.read_bytes()
    with Image.open(io.BytesIO(encoded)) as image:
        rgb = image.convert('RGB')
        prefix = f'RGB:{rgb.width}:{rgb.height}:'.encode()
        return (hashlib.sha256(encoded).hexdigest(),
                hashlib.sha256(prefix + rgb.tobytes()).hexdigest(),
                len(encoded), rgb.width, rgb.height)


def audit_images(data_root, frame, workers=4):
    """Decode and hash every source record; never drop or relabel a record."""
    if workers < 1:
        raise ValueError('workers must be positive')
    result = frame.sort_values('path').reset_index(drop=True).copy()
    root = image_root(data_root)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(pool.map(_image_hashes, (root/p for p in result.path)))
    for column, values in zip(CONTENT_COLUMNS, zip(*hashes)):
        result[column] = values
    return result


def build_groups(frame):
    """Take the transitive closure of patient, encoded-file and RGB identities."""
    result = frame.sort_values('path').reset_index(drop=True).copy()
    if result.empty or not result.path.is_unique:
        raise ValueError('Expected unique, nonempty GDR source records')
    for column in HASH_COLUMNS:
        if column not in result or not result[column].str.fullmatch(r'[0-9a-f]{64}').fillna(False).all():
            raise ValueError(f'Missing or invalid content hash: {column}')
    parent = list(range(len(result)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def connect(indices):
        first = int(indices[0])
        for index in indices[1:]:
            parent[find(int(index))] = find(first)

    patients = result[result.patient_id.ne('')]
    for indices in patients.groupby(['domain', 'patient_id'], sort=True).groups.values():
        connect(indices)
    for column in HASH_COLUMNS:
        for indices in result.groupby(column, sort=True).indices.values():
            connect(indices)
    result['group_id'] = [find(index) for index in range(len(result))]
    if result.groupby('group_id').domain.nunique().gt(1).any():
        raise ValueError('Cross-domain duplicate content would leak into held-out domain evaluation')
    names = result.groupby('group_id').path.min()
    result['group_id'] = result.group_id.map(names)
    return result


def assign_splits(frame, seed=0):
    """Shuffle intact components once, then choose the nearest 70/80% image cuts."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError('Split seed must be a non-negative integer')
    result = build_groups(frame)
    result['split'] = ''
    for domain in GDR_CLIENTS:
        local = result[result.domain == domain]
        sizes = local.groupby('group_id', sort=True).size()
        groups = sizes.index.to_numpy()
        if len(groups) < 3:
            raise ValueError(f'Too few split units for {domain}')
        # Include the domain so adding another dataset does not change prior splits.
        domain_seed = int.from_bytes(hashlib.sha256(f'{seed}:{domain}'.encode()).digest()[:8], 'little')
        order = np.random.Generator(np.random.PCG64(domain_seed)).permutation(len(groups))
        groups = groups[order]
        cumulative = sizes.loc[groups].to_numpy().cumsum()
        n_train, n_val = len(local)*7//10, len(local)//10
        train_cut = min(range(1, len(groups)-1), key=lambda cut: (abs(cumulative[cut-1]-n_train), cut))
        val_cut = min(range(train_cut+1, len(groups)),
                      key=lambda cut: (abs(cumulative[cut-1]-n_train-n_val), cut))
        membership = {g: split for split, part in zip(SPLITS, (groups[:train_cut],
                      groups[train_cut:val_cut], groups[val_cut:])) for g in part}
        result.loc[local.index, 'split'] = local.group_id.map(membership)
    validate_assignments(result)
    return result


def validate_assignments(frame):
    required = {'center','domain','image_id','path','label','source_split','source_row',
                'patient_id','group_id','split_unit','split', *CONTENT_COLUMNS}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError('Incomplete GDR assignments')
    if (not frame.path.is_unique or not frame.image_id.eq(frame.path).all()
            or set(frame.domain) != set(GDR_CLIENTS) or not frame.label.isin(range(5)).all()
            or set(frame.split) != set(SPLITS)):
        raise ValueError('Invalid GDR membership, classes or splits')
    if frame.groupby('group_id').split.nunique().ne(1).any():
        raise ValueError('Split group crosses train/validation/test')
    for column in HASH_COLUMNS:
        if frame.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f'Identical content crosses train/validation/test: {column}')
    patients = frame[frame.patient_id.ne('')]
    if patients.groupby(['domain', 'patient_id']).split.nunique().gt(1).any():
        raise ValueError('Patient crosses train/validation/test')
    expected = build_groups(frame)
    if not frame.sort_values('path').reset_index(drop=True).group_id.equals(expected.group_id):
        raise ValueError('Group IDs do not match patient/content connected components')
    for client, domain in enumerate(GDR_CLIENTS):
        part = frame[frame.domain == domain]
        if (not part.center.eq(client).all() or not part.split_unit.eq(SPLIT_UNITS[domain]).all()
                or set(part.split) != set(SPLITS)):
            raise ValueError(f'Invalid client/partition for {domain}')


def counts_for(frame):
    counts = {}
    for client, domain in enumerate(GDR_CLIENTS):
        part = frame[frame.domain == domain]
        counts[str(client)] = {'name':domain, 'images':len(part), 'unit':SPLIT_UNITS[domain],
            'groups':part.group_id.nunique(),
            'patients':part.patient_id[part.patient_id.ne('')].nunique(), 'splits':{}}
        for split in SPLITS:
            selected = part[part.split == split]
            counts[str(client)]['splits'][split] = {
                'images':len(selected), 'groups':selected.group_id.nunique(),
                'patients':selected.patient_id[selected.patient_id.ne('')].nunique(),
                'class_counts':{str(c):int((selected.label == c).sum()) for c in range(5)}}
    return counts


def leakage_report(frame):
    """Summarize both independent identity checks and the combined components."""
    duplicates = {}
    for column in HASH_COLUMNS:
        stats = frame.groupby(column).agg(images=('path','size'), splits=('split','nunique'),
                                         domains=('domain','nunique'), labels=('label','nunique'))
        repeated = stats[stats.images.gt(1)]
        conflicts = repeated[repeated.labels.gt(1)]
        duplicates[column] = {
            'groups':len(repeated), 'images':int(repeated.images.sum()),
            'cross_split_groups':int(repeated.splits.gt(1).sum()),
            'cross_domain_groups':int(repeated.domains.gt(1).sum()),
            'conflicting_label_groups':len(conflicts),
            'conflicting_label_images':int(conflicts.images.sum()),
        }
    patients = {}
    for domain in PATIENT_PATTERNS:
        part = frame[frame.domain.eq(domain)]
        grouped = part.groupby('patient_id')
        patients[domain] = {'patients':grouped.ngroups,
                            'cross_split_patients':int(grouped.split.nunique().gt(1).sum()),
                            'split_patients':{s:part[part.split.eq(s)].patient_id.nunique() for s in SPLITS}}
    return {'images':len(frame), 'unique_paths':frame.path.nunique(),
            'connected_groups':frame.group_id.nunique(),
            'cross_split_connected_groups':int(frame.groupby('group_id').split.nunique().gt(1).sum()),
            'duplicates':duplicates, 'patients':patients, 'retention_policy':RETENTION_POLICY}


def prepare_split(data_root, split_dir=None, seed=0, workers=4):
    directory = split_directory(data_root, split_dir)
    if directory.exists():
        frame, manifest, _ = load_split(data_root, directory, workers=workers)
        if manifest['split_seed'] != seed:
            raise ValueError('Existing split uses a different seed; choose a new directory')
        return frame, manifest, directory/'manifest.json'
    if workers < 1:
        raise ValueError('workers must be positive')
    source, sources = read_sources(data_root)
    frame = assign_splits(audit_images(data_root, source, workers), seed)
    directory.mkdir(parents=True, exist_ok=False)
    frame.to_csv(directory/'assignments.csv', index=False, lineterminator='\n')
    files = {}
    for domain in GDR_CLIENTS:
        for split in SPLITS:
            selected = frame[(frame.domain == domain) & (frame.split == split)]
            name = f'{domain}_{split}.txt'
            (directory/name).write_text(''.join(f'{r.path} {r.label}\n' for r in selected.itertuples()))
            files[name] = sha256_file(directory/name)
    json_write(directory/'verification.json', leakage_report(frame))
    manifest = {
        'protocol':PROTOCOL, 'created_at':datetime.now(timezone.utc).isoformat(),
        'split_seed':seed, 'ratios':[.7,.1,.2], 'split_units':SPLIT_UNITS,
        'allocation':ALLOCATION, 'retention_policy':RETENTION_POLICY,
        'stratified':False, 'numpy_version':np.__version__, 'policy_note':POLICY_NOTE,
        'source_repository':REPOSITORY, 'reference_tree':SOURCE_TREE,
        'source_files_sha256':sources, 'source_pool':'official_train_plus_crossval',
        'assignments_sha256':sha256_file(directory/'assignments.csv'), 'files_sha256':files,
        'verification_sha256':sha256_file(directory/'verification.json'),
        'clients':counts_for(frame), 'classes':list(GDR_CLASS_CODES), 'decoded_images':len(frame),
        'held_out_policy':'all_images_of_held_out_domain_for_U; no_train_or_validation',
        'visible_policy':'train_for_updates; validation_for_selection; test_for_G_and_P',
    }
    json_write(directory/'manifest.json', manifest)
    return load_split(data_root, directory, workers=workers)


def load_split(data_root, split_dir=None, *, verify_images=False, workers=4):
    directory = split_directory(data_root, split_dir)
    path = directory/'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; run tools/clip/prepare_gdr_split.py')
    manifest = json.loads(path.read_text())
    if manifest.get('protocol') == LEGACY_PROTOCOL:
        raise ValueError('Legacy GDR v1 has content/patient leakage; prepare and use the v2 split')
    if (manifest.get('protocol') != PROTOCOL or manifest.get('split_units') != SPLIT_UNITS
            or manifest.get('ratios') != [.7,.1,.2] or manifest.get('classes') != list(GDR_CLASS_CODES)
            or manifest.get('stratified') is not False or manifest.get('allocation') != ALLOCATION
            or manifest.get('retention_policy') != RETENTION_POLICY):
        raise ValueError('Unsupported GDR split protocol')
    if sha256_file(directory/'assignments.csv') != manifest['assignments_sha256']:
        raise ValueError('GDR assignments checksum changed')
    frame = pd.read_csv(directory/'assignments.csv', keep_default_na=False,
                        dtype={'patient_id':str, 'group_id':str, 'image_id':str, 'path':str,
                               'file_sha256':str, 'rgb_sha256':str})
    validate_assignments(frame)
    source, sources = read_sources(data_root)
    if sources != manifest['source_files_sha256']:
        raise ValueError('Official source split files changed')
    if source.path.tolist() != frame.path.tolist():
        raise ValueError('GDR assignments do not completely cover the original sources')
    if workers < 1:
        raise ValueError('workers must be positive')
    # File checks on every load bind the persisted RGB identities to unchanged images.
    # Explicit verification also recomputes every decoded RGB hash.
    if verify_images:
        audited = audit_images(data_root, source, workers)
        if not audited[list(CONTENT_COLUMNS)].equals(frame[list(CONTENT_COLUMNS)]):
            raise ValueError('GDR image content changed since split creation')
    else:
        root = image_root(data_root)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            hashes = list(pool.map(sha256_file, (root/p for p in source.path)))
        if hashes != frame.file_sha256.tolist():
            raise ValueError('GDR image content changed since split creation')
        audited = source.copy()
        audited[list(CONTENT_COLUMNS)] = frame[list(CONTENT_COLUMNS)]
    # Reconstruct grouping and membership from source labels, IDs and verified hashes.
    expected = assign_splits(audited, manifest['split_seed'])
    pd.testing.assert_frame_equal(frame, expected, check_dtype=False)
    if counts_for(frame) != manifest['clients'] or manifest['decoded_images'] != len(frame):
        raise ValueError('GDR counts do not match assignments')
    verification = directory/'verification.json'
    if sha256_file(verification) != manifest['verification_sha256']:
        raise ValueError('GDR verification checksum changed')
    if json.loads(verification.read_text()) != leakage_report(frame):
        raise ValueError('GDR verification does not match assignments')
    expected_files = {f'{d}_{s}.txt' for d in GDR_CLIENTS for s in SPLITS}
    if set(manifest['files_sha256']) != expected_files:
        raise ValueError('Missing GDR per-domain split file')
    for name, digest in manifest['files_sha256'].items():
        if sha256_file(directory/name) != digest:
            raise ValueError(f'GDR split file changed: {name}')
        domain, split = name[:-4].rsplit('_', 1)
        selected = frame[(frame.domain == domain) & (frame.split == split)]
        if (directory/name).read_text() != ''.join(f'{r.path} {r.label}\n' for r in selected.itertuples()):
            raise ValueError(f'GDR split file membership mismatch: {name}')
    return frame, manifest, path
