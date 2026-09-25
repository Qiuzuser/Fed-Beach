"""Portable shared-five-label CXR manifests, with explicit QU identity limits.

Image-family separation is not a claim of patient separation. The training
entry requires an explicit opt-in for unidentified QU records, plus complete
local class coverage in every split so BACC has the same meaning everywhere.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil

import pandas as pd

from datautil.covidxr_split import (
    CLIENTS, SPLITS, _safe_relative, _summary, assign_groups, sha256_file,
    validate_assignments, write_json,
)

RELEASED_PROTOCOL = 'covidxr_four_sources_shared5_v2'
PROTOCOL = 'covidxr_four_sources_shared5_qu_group_stratified_v3'
LABELS = (
    ('Normal', 'COVID-19'),
    ('Normal', 'Non-COVID Pneumonia'),
    ('Normal', 'Non-COVID Pneumonia', 'COVID-19'),
    ('Normal', 'Abnormal without Lung Opacity', 'Lung Opacity'),
)
GLOBAL_LABELS = ('Normal', 'Non-COVID Pneumonia', 'COVID-19',
                 'Abnormal without Lung Opacity', 'Lung Opacity')
GLOBAL_IDS = [[GLOBAL_LABELS.index(name) for name in labels] for labels in LABELS]


def validate_shared5(frame, require_coverage=True):
    for cid, (source, names, ids) in enumerate(zip(CLIENTS, LABELS, GLOBAL_IDS)):
        local = frame[frame.client == cid]
        if local.empty or set(local.source) != {source}:
            raise ValueError('CXR client/source mapping differs')
        if not set(local.label) <= set(range(len(names))):
            raise ValueError(f'Invalid local label for {source}')
        if (local.label != local.local_label).any():
            raise ValueError(f'Conflicting local labels for {source}')
        if local.label.map(dict(enumerate(names))).tolist() != local.label_name.tolist():
            raise ValueError(f'Conflicting local label names for {source}')
        if local.label.map(dict(enumerate(ids))).tolist() != local.global_label.tolist():
            raise ValueError(f'Conflicting global labels for {source}')
    if not set(frame.client) <= set(range(len(CLIENTS))):
        raise ValueError('Invalid client ID')
    if (frame.exclusion_reason != '').any() or (frame.split == '').any():
        raise ValueError('Excluded or unassigned images in training membership')
    for column in ('group_id', 'image_family', 'rgb_sha256', 'file_sha256'):
        if (frame[column] == '').any():
            raise ValueError(f'Missing audit evidence: {column}')
    validate_assignments(frame, labels=LABELS, require_coverage=require_coverage)


def _check_hash(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'CXR audited artifact changed: {path}')


def _read_manifest(root, output):
    """Check label semantics, audit provenance and membership before image reads."""
    root, output = Path(root), Path(output)
    path = output / 'manifest.json'
    manifest = json.loads(path.read_text())
    if (manifest['protocol'] not in (RELEASED_PROTOCOL, PROTOCOL)
            or manifest['clients'] != list(CLIENTS)
            or manifest['client_labels'] != [list(x) for x in LABELS]
            or manifest['global_labels'] != list(GLOBAL_LABELS)
            or manifest['client_global_ids'] != GLOBAL_IDS):
        raise ValueError('Incompatible CXR shared5 label protocol')
    for filename, key in [('assignments.csv', 'assignments_sha256'),
                          ('label_mapping.json', 'label_mapping_sha256')]:
        _check_hash(output / filename, manifest[key])
    mapping = json.loads((output / 'label_mapping.json').read_text())
    if ([x['name'] for x in mapping['global_labels']] != list(GLOBAL_LABELS)
            or [x['id'] for x in mapping['global_labels']] != list(range(5))
            or [(x['client'], x['source'], x['local_labels'], x['global_ids']) for x in mapping['clients']]
            != [(cid, source, list(LABELS[cid]), GLOBAL_IDS[cid]) for cid, source in enumerate(CLIENTS)]):
        raise ValueError('CXR label mapping disagrees with manifest')
    audit = root / manifest['audit_directory']
    for filename, key in [('inventory.csv', 'inventory_sha256'),
                          ('image_audit.json', 'audit_sha256'),
                          ('duplicate_audit.json', 'duplicate_audit_sha256')]:
        _check_hash(audit / filename, manifest[key])
    for name, digest in manifest['source_sha256'].items():
        _check_hash(root / name, digest)
    for filename, key in [('duplicate_edges.csv', 'edges_sha256'),
                          ('duplicate_pairs.csv', 'pairs_sha256')]:
        _check_hash(audit / filename, manifest['duplicate_audit'][key])
    frame = pd.read_csv(output / 'assignments.csv', keep_default_na=False)
    validate_shared5(frame, require_coverage=False)
    if _summary(frame, LABELS) != manifest['summary']:
        raise ValueError('CXR manifest summary disagrees with membership')
    if manifest['protocol'] == PROTOCOL:
        parent = manifest['membership_parent']
        _check_hash(output / 'parent_manifest.json', parent['manifest_sha256'])
        parent_manifest = json.loads((output / 'parent_manifest.json').read_text())
        _check_hash(output / 'parent_assignments.csv', parent['assignments_sha256'])
        if parent_manifest['assignments_sha256'] != parent['assignments_sha256']:
            raise ValueError('CXR parent manifest disagrees with membership')
        previous = pd.read_csv(output / 'parent_assignments.csv', keep_default_na=False)
        # Resplitting may only change QU split/split_origin, never retained data.
        columns = [c for c in previous.columns if c not in ('split', 'split_origin')]
        if not previous[columns].equals(frame[columns]):
            raise ValueError('CXR resplit changed retained images or labels')
        non_qu = previous.source != 'QU'
        if not previous.loc[non_qu].equals(frame.loc[non_qu]):
            raise ValueError('CXR resplit changed a non-QU assignment')
    return frame, manifest, path.resolve()


def _verify_images(root, frame):
    """Hash bytes rather than requiring timestamps from the archive author's host."""
    root = Path(root)

    def verify(row):
        image = root / row.relative_path
        _safe_relative(root, image)
        if image.stat().st_size != row.file_bytes:
            raise ValueError(f'Image size changed after CXR audit: {row.relative_path}')
        _check_hash(image, row.file_sha256)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(verify, frame.itertuples(index=False)):
            pass


def load_shared5(root, output, allow_qu_unidentified=False):
    frame, manifest, path = _read_manifest(root, output)
    validate_shared5(frame)
    unknown = frame[frame.patient_key == '']
    if not unknown.empty:
        if not allow_qu_unidentified or set(unknown.source) != {'QU'}:
            raise ValueError('Unverified patient identities: QU requires explicit '
                             '--covidxr_allow_qu_unidentified; other sources must have IDs')
        if not manifest.get('allow_qu_unidentified') or manifest['ready_for_strict_patient_training']:
            raise ValueError('Manifest misrepresents QU patient isolation')
    if not manifest.get('ready_for_training'):
        raise ValueError('CXR manifest is not ready for complete-class BACC')
    _verify_images(root, frame)
    return frame, manifest, path


def resplit_qu(frame, seed=0):
    """Keep every retained image, with deterministic class-balanced QU families."""
    validate_shared5(frame, require_coverage=False)
    result = frame.copy()
    qu = assign_groups(frame[frame.source == 'QU'], seed=seed,
                       allow_partial=True, labels=LABELS)
    result.loc[qu.index, 'split'] = qu.split
    result.loc[qu.index, 'split_origin'] = 'QU_group_stratified_80_10_10'
    validate_shared5(result)
    return result


def prepare_qu_split(root, source, output, seed=0):
    """Write an experiment-specific manifest; never alter the source dataset."""
    root, source, output = Path(root), Path(source), Path(output)
    if (output / 'manifest.json').exists():
        _, manifest, path = load_shared5(root, output, allow_qu_unidentified=True)
        if manifest['protocol'] != PROTOCOL or manifest['split_seed'] != seed:
            raise ValueError('Existing split differs; use another output directory')
        return manifest, path
    frame, parent, parent_path = _read_manifest(root, source)
    if parent['protocol'] != RELEASED_PROTOCOL:
        raise ValueError('QU resplit must start from the released shared5 manifest')
    _verify_images(root, frame)
    assignments = resplit_qu(frame, seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output / 'assignments.csv', index=False)
    shutil.copyfile(source / 'label_mapping.json', output / 'label_mapping.json')
    shutil.copyfile(parent_path, output / 'parent_manifest.json')
    shutil.copyfile(source / 'assignments.csv', output / 'parent_assignments.csv')
    manifest = copy.deepcopy(parent)
    manifest.update(
        protocol=PROTOCOL, split_seed=seed, qu_split_policy='group_stratified_80_10_10',
        ready_for_training=True, ready_for_strict_patient_training=False, blockers=[],
        assignments_sha256=sha256_file(output / 'assignments.csv'),
        summary=_summary(assignments, LABELS),
        split_origin_counts=assignments.groupby(['source', 'split_origin']).size().rename('images').reset_index().to_dict('records'),
        qu_released_split_changes=int(((assignments.source == 'QU') & (assignments.split != frame.split)).sum()),
        membership_parent={'directory': str(source.resolve()), 'manifest_sha256': sha256_file(parent_path),
                           'assignments_sha256': parent['assignments_sha256']},
    )
    write_json(output / 'manifest.json', manifest)
    return manifest, (output / 'manifest.json').resolve()
