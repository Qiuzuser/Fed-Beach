"""Patient-disjoint CAMELYON17-WILDS splits and exact RGB-content auditing.

This module has no torch dependency. Original PNGs and metadata are never changed.
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from PIL import Image


PROTOCOL = 'camelyon17_patient_80_10_10_v1'
SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([.8, .1, .1])
DEFAULT_DIRECTORY = 'splits/patient_80_10_10_seed0_v1'
METADATA_COLUMNS = ('patient', 'node', 'x_coord', 'y_coord', 'tumor', 'slide', 'center')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def read_metadata(root):
    frame = pd.read_csv(Path(root) / 'metadata.csv', index_col=0)
    if frame.empty or not frame.index.is_unique:
        raise ValueError('CAMELYON17 metadata must have unique sample IDs and be nonempty')
    for column in METADATA_COLUMNS:
        values = pd.to_numeric(frame[column], errors='raise')
        if values.isna().any() or (values != values.astype('int64')).any():
            raise ValueError(f'Invalid integer metadata: {column}')
        frame[column] = values.astype('int64')
    if set(frame.tumor) != {0, 1}:
        raise ValueError('CAMELYON17 must contain normal (0) and tumor (1) labels')
    if frame.duplicated(['patient', 'node', 'x_coord', 'y_coord']).any():
        raise ValueError('Duplicate patch coordinates in metadata')
    if (frame.groupby('patient').center.nunique() > 1).any():
        raise ValueError('A patient occurs in multiple hospitals; cannot isolate a hospital')
    frame = frame.reset_index(names='sample_id')
    frame['relative_path'] = [
        f'patches/patient_{p:03d}_node_{n}/patch_patient_{p:03d}_node_{n}_x_{x}_y_{y}.png'
        for p, n, x, y in frame[['patient', 'node', 'x_coord', 'y_coord']].itertuples(index=False, name=None)
    ]
    if not frame.relative_path.is_unique:
        raise ValueError('Duplicate image paths in metadata')
    return frame


def _rgb_hash(path):
    # Decode pixels: differently compressed PNGs with identical RGB also match.
    with Image.open(path) as image:
        if image.size != (96, 96):
            raise ValueError(f'Expected a 96x96 patch: {path} has size {image.size}')
        image.load()  # Check truncated/corrupt inputs during preparation.
        digest = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
    return digest


def audit_images(root, output, workers=8, reuse=True):
    """Read every image once; cache the completed audit, never a partial scan."""
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = read_metadata(root)
    metadata_hash = sha256_file(root / 'metadata.csv')
    cache, audit_path = output / 'image_hashes.csv', output / 'image_audit.json'
    if reuse and cache.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if (audit['metadata_sha256'] != metadata_hash
                or audit['image_hashes_sha256'] != sha256_file(cache)):
            raise ValueError('Image audit does not match the metadata or hash inventory')
        inventory = pd.read_csv(cache, dtype={'rgb_sha256': str})
        if inventory.sample_id.tolist() != metadata.sample_id.tolist():
            raise ValueError('Image audit sample IDs do not match metadata')
        metadata['rgb_sha256'] = inventory.rgb_sha256
        return metadata, audit

    if workers < 1:
        raise ValueError('workers must be positive')
    temporary = cache.with_name(cache.name + '.tmp')
    hashes = []
    started = time.monotonic()
    with temporary.open('w', newline='') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(['sample_id', 'rgb_sha256'])
        # Bound in-flight tasks and memory instead of submitting 455,954 futures.
        for start in range(0, len(metadata), 2048):
            batch = metadata.iloc[start:start + 2048]
            batch_hashes = list(pool.map(_rgb_hash, (root / p for p in batch.relative_path)))
            hashes.extend(batch_hashes)
            writer.writerows(zip(batch.sample_id, batch_hashes))
            completed = start + len(batch)
            if start == 0 or completed % 20480 == 0 or completed == len(metadata):
                print(f'RGB audit: {completed:,}/{len(metadata):,} images '
                      f'({time.monotonic() - started:.1f}s)', flush=True)
    temporary.replace(cache)
    metadata['rgb_sha256'] = hashes
    duplicated = metadata[metadata.rgb_sha256.duplicated(keep=False)]
    groups = duplicated.groupby('rgb_sha256')
    audit = {
        'version': 1,
        'metadata_sha256': metadata_hash,
        'hash_algorithm': 'sha256_of_decoded_96x96_RGB_pixels',
        'images_scanned': len(metadata),
        'unique_rgb_images': int(metadata.rgb_sha256.nunique()),
        'duplicate_content_groups': int(groups.ngroups),
        'duplicate_content_rows': len(duplicated),
        'content_groups_spanning_patients': int((groups.patient.nunique() > 1).sum()),
        'content_groups_spanning_hospitals': int((groups.center.nunique() > 1).sum()),
        'image_hashes_sha256': sha256_file(cache),
        'completed_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
    }
    write_json(audit_path, audit)
    print(json.dumps(audit, indent=2), flush=True)
    return metadata, audit


def _patient_groups(frame):
    """Keep patients linked by identical RGB patches in one partition as well."""
    patients = sorted(int(p) for p in frame.patient.unique())
    parent = {p: p for p in patients}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    duplicate_rows = frame[frame.rgb_sha256.duplicated(keep=False)]
    for _, group in duplicate_rows.groupby('rgb_sha256', sort=True):
        ids = sorted(int(p) for p in group.patient.unique())
        for p in ids[1:]:
            parent[find(p)] = find(ids[0])
    groups = {}
    for patient in patients:
        groups.setdefault(find(patient), []).append(patient)
    return sorted(groups.values())


def assign_patients(frame, seed=0):
    """Exhaustively assign the small number of complete patient groups per site.

    Minimize deviations of patch proportions AND per-class proportions from
    80/10/10. This uses only dataset counts/labels, never model performance.
    """
    if (frame.groupby('rgb_sha256').center.nunique() > 1).any():
        raise ValueError('Identical RGB content crosses hospitals; cannot guarantee unseen-domain isolation')
    assignments = {}
    for center, local in frame.groupby('center', sort=True):
        groups = _patient_groups(local)
        if not 3 <= len(groups) <= 12:
            raise ValueError(f'Hospital {center} has {len(groups)} independent patient groups; '
                             'this exhaustive splitter requires 3..12')
        # Fixed preparation seed is independent of all subsequent training seeds.
        random.Random(seed + int(center)).shuffle(groups)
        counts = np.array([
            [int(((local.patient.isin(group)) & (local.tumor == label)).sum()) for label in (0, 1)]
            for group in groups
        ])
        totals = counts.sum(axis=0)
        if (totals == 0).any():
            raise ValueError(f'Hospital {center} lacks one class')
        best_score, best_choice = float('inf'), None
        for choice in itertools.product(range(3), repeat=len(groups)):
            if len(set(choice)) != 3:
                continue
            split_counts = np.stack([
                np.bincount(choice, weights=counts[:, label], minlength=3) for label in (0, 1)
            ], axis=1)
            if (split_counts == 0).any():
                continue
            score = float(
                np.square(split_counts.sum(axis=1) / totals.sum() - RATIOS).mean()
                + np.square(split_counts / totals - RATIOS[:, None]).mean()
            )
            if score < best_score - 1e-15:
                best_score, best_choice = score, choice
        if best_choice is None:
            raise ValueError(f'Hospital {center} cannot populate both classes in all three splits without leakage')
        for group, split in zip(groups, best_choice):
            assignments.update({patient: SPLITS[split] for patient in group})
    result = frame.copy()
    if 'split' in result:
        result = result.rename(columns={'split': 'wilds_split'})
    result['split'] = result.patient.map(assignments)
    validate_assignments(result)
    return result


def validate_assignments(frame):
    if frame.empty or not frame.sample_id.is_unique or not frame.relative_path.is_unique:
        raise ValueError('Assignments must contain each sample and image path exactly once')
    if frame.split.isna().any() or set(frame.split) != set(SPLITS):
        raise ValueError('Assignments must use train, validation, and test')
    if not frame.rgb_sha256.astype(str).str.fullmatch(r'[0-9a-f]{64}').all():
        raise ValueError('Invalid/missing RGB SHA256 content audit')
    if (frame.groupby('patient').center.nunique() > 1).any():
        raise ValueError('Patient occurs in multiple hospitals')
    if (frame.groupby('patient').split.nunique() > 1).any():
        raise ValueError('Patient leakage across partitions')
    if (frame.groupby(['patient', 'node']).split.nunique() > 1).any():
        raise ValueError('Slide leakage across partitions')
    if (frame.groupby('rgb_sha256').split.nunique() > 1).any():
        raise ValueError('Identical RGB image leakage across partitions')
    if (frame.groupby('rgb_sha256').center.nunique() > 1).any():
        raise ValueError('Identical RGB image leakage across hospitals')
    for center, local in frame.groupby('center'):
        for split in SPLITS:
            if set(local.loc[local.split == split, 'tumor']) != {0, 1}:
                raise ValueError(f'Hospital {center} {split} must contain both classes')


def _summary(frame):
    hospitals = {}
    for center, local in frame.groupby('center', sort=True):
        hospitals[str(int(center))] = {
            split: {
                'patients': sorted(int(p) for p in group.patient.unique()),
                'patient_count': int(group.patient.nunique()),
                'images': len(group),
                'image_fraction': len(group) / len(local),
                'normal': int((group.tumor == 0).sum()),
                'tumor': int((group.tumor == 1).sum()),
            }
            for split in SPLITS for group in [local[local.split == split]]
        }
    return hospitals


def prepare_split(metadata, audit, output):
    """Publish manifest last, after all membership and leakage checks succeed."""
    output = Path(output)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (existing.get('protocol') != PROTOCOL
                or existing.get('metadata_sha256') != audit['metadata_sha256']
                or existing.get('image_hashes_sha256') != audit['image_hashes_sha256']):
            raise ValueError('Existing split differs; use a new output directory to preserve it')
        assignments = pd.read_csv(output / 'assignments.csv', dtype={'rgb_sha256': str})
        if sha256_file(output / 'assignments.csv') != existing['assignments_sha256']:
            raise ValueError('Existing split membership is corrupt')
        validate_assignments(assignments)
        print(f'Existing verified split retained: {manifest_path}', flush=True)
        return existing
    frame = assign_patients(metadata)
    output.mkdir(parents=True, exist_ok=True)
    assignment_path = output / 'assignments.csv'
    frame.to_csv(assignment_path, index=False)
    membership_files = {}
    for center, local in frame.groupby('center', sort=True):
        directory = output / f'hospital_{center}'
        directory.mkdir(exist_ok=True)
        for split in SPLITS:
            path = directory / f'{split}.csv'
            local[local.split == split].to_csv(path, index=False)
            membership_files[str(path.relative_to(output))] = sha256_file(path)
    patients = frame.groupby(['center', 'patient', 'split'], sort=True).agg(
        images=('sample_id', 'size'), tumor=('tumor', 'sum')).reset_index()
    patients['normal'] = patients.images - patients.tumor
    patients.to_csv(output / 'patients.csv', index=False)
    summary = _summary(frame)
    manifest = {
        'protocol': PROTOCOL,
        'split_seed': 0,
        'target_image_ratios': dict(zip(SPLITS, RATIOS.tolist())),
        'grouping': 'patient; merge patients connected by identical decoded RGB content',
        'selection': 'exhaustive_minimum_MSE_of_image_and_per_class_fractions; require_both_classes',
        'source': 'CAMELYON17-WILDS images; custom patient-disjoint federated protocol, not WILDS official split',
        'metadata_sha256': audit['metadata_sha256'],
        'image_hashes_sha256': audit['image_hashes_sha256'],
        'assignments_sha256': sha256_file(assignment_path),
        'membership_files_sha256': membership_files,
        'images': len(frame),
        'patients': int(frame.patient.nunique()),
        'hospitals': summary,
        'audit': {**audit, 'patient_overlap': 0, 'slide_overlap': 0,
                  'path_overlap': 0, 'rgb_content_overlap': 0, 'unassigned_images': 0},
        'held_out_policy': 'all images of the held-out hospital; never train/validate/calibrate on that hospital',
    }
    lines = [
        '# CAMELYON17-WILDS 患者隔离划分', '',
        '目标：训练80%、验证10%、测试10%。患者完整性优先，比例为软目标。',
        '同一患者的全部切片/图像保留在同一子集；内容相同的跨患者图像连接的患者也整体分组。',
        '只生成索引，不移动、删除、复制或修改原图。原始 metadata.csv 的 split 不用于新划分。', '',
        '| 医院 | 子集 | 患者数 | 图像数 | 占本院比例 | 正常 | 肿瘤 | 患者ID |',
        '|---|---|---:|---:|---:|---:|---:|---|',
    ]
    for center, splits in summary.items():
        for split, counts in splits.items():
            lines.append(f'| {center} | {split} | {counts["patient_count"]} | {counts["images"]} | '
                         f'{counts["image_fraction"]:.2%} | {counts["normal"]} | {counts["tumor"]} | '
                         + ', '.join(map(str, counts['patients'])) + ' |')
    lines += ['', f'总图像数：{len(frame)}；患者数：{manifest["patients"]}。',
              '已核查全部图像可解码为96×96 RGB，跨子集患者/切片/路径/相同RGB内容重叠均为0。',
              '精确RGB哈希不能证明不存在相似但不完全相同的图像；患者隔离防止同患者的相邻切块跨子集。',
              '五折留一医院时，留出医院的全部图像只用于U；其本地train/validation/test标记均不用于训练或选模。',
              '所有方法和训练随机种子共用此固定清单。原图若有修改，应在新目录中重新审计和生成清单。', '']
    (output / 'README.md').write_text('\n'.join(lines))
    write_json(manifest_path, manifest)
    print('\n'.join(lines), flush=True)
    return manifest


def load_split(root, output=None):
    """Fail closed if preparation is missing or metadata/membership has changed."""
    root = Path(root)
    output = Path(output) if output else root / DEFAULT_DIRECTORY
    path = output / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError(
            f'Missing audited patient split: {path}. Prepare it first with '
            f'python tools/prepare_camelyon17_split.py --root {root}')
    manifest = json.loads(path.read_text())
    if manifest.get('protocol') != PROTOCOL:
        raise ValueError('Unsupported CAMELYON17 split protocol')
    if manifest['metadata_sha256'] != sha256_file(root / 'metadata.csv'):
        raise ValueError('CAMELYON17 metadata changed since the patient split was prepared')
    if manifest['assignments_sha256'] != sha256_file(output / 'assignments.csv'):
        raise ValueError('CAMELYON17 split membership changed or is corrupt')
    frame = pd.read_csv(output / 'assignments.csv', dtype={'rgb_sha256': str})
    source = read_metadata(root)
    for column in ('sample_id', *METADATA_COLUMNS, 'relative_path'):
        if frame[column].tolist() != source[column].tolist():
            raise ValueError(f'Split does not exactly cover source metadata: {column}')
    validate_assignments(frame)
    if _summary(frame) != manifest['hospitals']:
        raise ValueError('Split summary does not match actual membership')
    return frame, manifest, path.resolve()
