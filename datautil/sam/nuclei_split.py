"""Immutable Nuclei 70/10/20 membership, with documented mixed grouping.

TCGA participant barcodes and TNBC slide/patient groups stay together. PanNuke
has no patient/WSI mapping in this release; its units are images (plus exact
duplicates), and no patient independence is claimed for those four clients.
The shared source arrays and upstream five-fold files are never rewritten.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

from datautil.common.split_common import SPLITS, _load_array, sha256_file, target_counts, write_json

CLIENTS = ['PanNuke2Adrenal_gland', 'PanNuke2Esophagus', 'PanNuke3Bile-duct',
           'PanNuke3Uterus', 'MoNuSAC2020', 'TNBC', 'MoNuSAC2018']
CLASS_NAMES = ['Nucleus']
LABEL_PROTOCOL = 'nuclei_binary_semantic_v1'
LEGACY_SPLIT_PROTOCOL = 'nuclei_mixed_group_70_10_20_seed0_v1'
SPLIT_PROTOCOL = 'nuclei_mixed_group_70_10_20_v2'
DEFAULT_ROOT = '/public/xingyuezhao/research/icml/list/Nuclei_1024'
DEFAULT_SPLIT_DIR = (Path(__file__).resolve().parents[2] / 'dataset' / 'SAM-Nuclei'
                     / 'splits' / 'mixed_group_70_10_20_seed0_v2')
DEFAULT_RESULT_DIR = './result/SAM/nuclei_70_10_20'
GROUPED_CLIENTS = ['MoNuSAC2020', 'TNBC', 'MoNuSAC2018']
LIMITATIONS = [
    'PanNuke patient/WSI identity is unavailable; its four clients use image groups, not patient groups.',
    'Exact image and known participant/slide overlap is checked; unknown crops/near duplicates cannot be ruled out.',
    'Seven clients represent tissue or dataset domains, not seven hospitals.',
    'Binary masks support semantic nuclei segmentation, not instance segmentation.',
]


def label_metadata():
    return {'protocol': LABEL_PROTOCOL, 'classes': CLASS_NAMES,
            'definition': 'one binary foreground channel: all annotated nuclei',
            'empty_policy': 'keep empty masks; Dice both empty=1, one empty=0'}


def source_group(client, filename):
    if client in ('MoNuSAC2018', 'MoNuSAC2020'):
        match = re.match(r'^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-', filename)
        if match is None:
            raise ValueError(f'Unrecognized TCGA participant barcode: {client}/{filename}')
        return match[1], 'tcga_participant'
    if client == 'TNBC':
        match = re.fullmatch(r'(0[1-9]|1[01])_\d+\.png\.npy', filename)
        if match is None:
            raise ValueError(f'Unrecognized TNBC Slide_01..11 image: {filename}')
        return 'TNBC:' + match[1], 'tnbc_patient_slide'
    return '', 'image_patient_unknown'


def audit_sources(root, workers=4):
    root = Path(root)
    tasks = []
    for client in CLIENTS:
        images = {p.name for p in (root / client / 'data_npy').glob('*.npy')}
        labels = {p.name for p in (root / client / 'label_npy').glob('*.npy')}
        if not images or images != labels:
            raise ValueError(f'Missing or unpaired Nuclei arrays: {client}')
        tasks.extend((client, name) for name in sorted(images))

    def inspect(task):
        client, name = task
        image, image_info = _load_array(root / client / 'data_npy' / name)
        label, label_info = _load_array(root / client / 'label_npy' / name)
        if (image.shape != (1024, 1024, 3) or not np.issubdtype(image.dtype, np.number)
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
            raise ValueError(f'Expected finite 1024x1024 RGB in [0,255]: {client}/{name}')
        if label.shape != (256, 256, 1) or not np.isin(label, [0, 1]).all():
            raise ValueError(f'Expected 256x256x1 binary label: {client}/{name}')
        # Compare the numeric FP32 pixels consumed by both backbones, even when
        # two .npy files use different storage dtypes/headers.
        pixels = np.asarray(image, dtype='<f4', order='C')
        image_info['content_sha256'] = hashlib.sha256(pixels.tobytes()).hexdigest()
        patient, kind = source_group(client, name)
        return {'sample_id': f'{client}/{name}', 'client': client, 'filename': name,
                'patient_id': patient, 'grouping': kind,
                'foreground_pixels': int(label.sum()), 'image_dtype': str(image.dtype),
                **{f'image_{k}': v for k, v in image_info.items()},
                **{f'label_{k}': v for k, v in label_info.items()}}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(inspect, tasks), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(tasks):
                print(f'Audited Nuclei image/mask pairs: {i}/{len(tasks)}', flush=True)
    frame = pd.DataFrame(rows)
    # Do not silently carry shared identities into an unseen-domain experiment.
    for column in ('patient_id', 'image_content_sha256'):
        local = frame[frame[column] != '']
        bad = local.groupby(column).client.nunique()
        if bad.gt(1).any():
            raise ValueError(f'Cross-domain {column} overlap needs an explicit exclusion policy: '
                             f'{list(bad[bad > 1].index)}')
    for _, group in frame.groupby('image_content_sha256'):
        if group.label_content_sha256.nunique() > 1:
            raise ValueError(f'Identical image has conflicting labels: {list(group.sample_id)}')
    return frame


def assign_groups(frame, seed=0):
    """PanNuke: seeded image sampling; documented patients: whole-group allocation.

PanNuke follows the image-sampling unit of FedFMS's divide_val.py, with the
user's extra 20% test partition. It does not balance foreground area or use
label statistics to select images. Known-patient clients retain v1 membership.
"""
    from datautil.common.split_common import assign_patients
    frame = frame.sort_values(['client', 'filename']).reset_index(drop=True).copy()
    frame['group_id'] = ''
    frame['stratum'] = ''
    frame['split'] = ''
    allocations = {}
    image_rng = random.Random(seed)
    for client in CLIENTS:
        local = frame[frame.client == client].copy()
        parent = {i: i for i in local.index}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for column in ('patient_id', 'image_content_sha256'):
            for key, group in local.groupby(column):
                if not key:
                    continue
                members = list(group.index)
                for i in members[1:]:
                    parent[root(i)] = root(members[0])
        components = {}
        for i in local.index:
            components.setdefault(root(i), []).append(i)
        for members in components.values():
            identity = '|'.join(sorted(local.loc[members, 'sample_id']))
            local.loc[members, 'group_id'] = client + ':' + hashlib.sha256(identity.encode()).hexdigest()[:20]
        if client not in GROUPED_CLIENTS:
            if local.group_id.nunique() != len(local):
                raise ValueError('PanNuke random image split requires deduplicated images')
            counts = target_counts(len(local))
            # As in FedFMS: sample validation images first from a fixed list.
            # Sorting and explicit integer rounding make our 7:1:2 adaptation
            # reproducible; upstream is a 9:1 train/validation protocol.
            validation = image_rng.sample(list(local.index), int(counts[1]))
            remaining = sorted(set(local.index) - set(validation))
            test = image_rng.sample(remaining, int(counts[2]))
            local['split'] = 'train'
            local.loc[validation, 'split'] = 'validation'
            local.loc[test, 'split'] = 'test'
            local['stratum'] = 'image_random'
            frame.loc[local.index, ['group_id', 'stratum', 'split']] = local[['group_id', 'stratum', 'split']]
            allocations[client] = {
                'method': 'random.Random.sample; validation first, then test from remaining images',
                'seed': seed, 'filename_order': 'sorted', 'foreground_stratification': False,
                'target_images': dict(zip(SPLITS, counts.tolist())),
                'actual_images': {split: int(local.split.eq(split).sum()) for split in SPLITS},
                'reference': 'https://github.com/LIU-YUXI/FedFMS/blob/main/divide_val.py'}
            continue
        nonempty = local.loc[local.foreground_pixels > 0, 'foreground_pixels']
        edges = np.unique(np.quantile(nonempty, [.25, .5, .75])) if len(nonempty) else []
        local['stratum'] = [
            'empty' if n == 0 else f'foreground_q{np.searchsorted(edges, n, side="right") + 1}'
            for n in local.foreground_pixels]
        # Reuse the tested whole-group MILP; its temporary patient_id variable
        # is an allocation unit, not a claim about PanNuke patient identity.
        mapping = local[['filename', 'group_id']].rename(columns={'group_id': 'patient_id'})
        assigned, stats = assign_patients(local.drop(columns='patient_id'), mapping, seed, time_limit=20)
        split_by_file = assigned.set_index('filename').split
        local['split'] = local.filename.map(split_by_file)
        frame.loc[local.index, ['group_id', 'stratum', 'split']] = local[['group_id', 'stratum', 'split']]
        allocations[client] = stats
    validate_assignments(frame)
    return frame, allocations


def validate_assignments(frame):
    if frame.empty or not frame.sample_id.is_unique or frame[['client', 'filename']].duplicated().any():
        raise ValueError('Invalid Nuclei membership')
    if set(frame.client) != set(CLIENTS) or set(frame.split) != set(SPLITS):
        raise ValueError('Expected seven Nuclei clients and three splits')
    for row in frame.itertuples(index=False):
        if Path(row.filename).name != row.filename or not row.filename.endswith('.npy'):
            raise ValueError('Unsafe Nuclei filename')
        if row.sample_id != f'{row.client}/{row.filename}':
            raise ValueError('Inconsistent sample ID')
        if (row.patient_id, row.grouping) != source_group(row.client, row.filename):
            raise ValueError('Patient identity differs from documented source rule')
    if frame.group_id.eq('').any() or frame.groupby('group_id').split.nunique().gt(1).any():
        raise ValueError('An allocation group crosses train/validation/test')
    for column in ('patient_id', 'image_content_sha256'):
        local = frame[frame[column] != '']
        if local.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f'{column} crosses train/validation/test')
        if local.groupby(column).client.nunique().gt(1).any():
            raise ValueError(f'{column} crosses held-out domains')
    for client, local in frame.groupby('client'):
        if set(local.split) != set(SPLITS):
            raise ValueError(f'Empty partition: {client}')


def prepare_split(root=DEFAULT_ROOT, output=DEFAULT_SPLIT_DIR, seed=0, workers=4):
    output, root = Path(output), Path(root)
    if output.exists():
        raise FileExistsError(f'Immutable split already exists: {output}')
    frame, allocations = assign_groups(audit_sources(root, workers), seed)
    output.mkdir(parents=True)
    frame.to_csv(output / 'assignments.csv', index=False)
    artifacts = {'assignments.csv': sha256_file(output / 'assignments.csv')}
    counts = {}
    for client in CLIENTS:
        local = frame[frame.client == client]
        counts[client] = {'total_images': len(local), 'allocation_groups': local.group_id.nunique(),
                          'grouping': sorted(local.grouping.unique()), 'splits': {}}
        for split in SPLITS:
            part = local[local.split == split]
            name = f'{client}/{split}.csv'
            path = output / name
            path.parent.mkdir(exist_ok=True)
            part.to_csv(path, index=False)
            artifacts[name] = sha256_file(path)
            counts[client]['splits'][split] = {
                'images': len(part), 'groups': part.group_id.nunique(),
                'empty_masks': int(part.foreground_pixels.eq(0).sum())}
    manifest = {
        'status': 'complete', 'protocol': SPLIT_PROTOCOL, 'split_seed': seed,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_data_root': str(root.resolve()), 'total_images': len(frame),
        'client_order': CLIENTS, 'ratios': dict(zip(SPLITS, [.7, .1, .2])),
        'ratio_unit': 'image counts subject to indivisible documented groups',
        'split_level': 'mixed_patient_slide_and_image', 'patient_disjoint': False,
        'pannuke_policy': 'seeded_random_images_without_foreground_stratification',
        'patient_disjoint_clients': GROUPED_CLIENTS,
        'patient_unknown_clients': CLIENTS[:4], 'limitations': LIMITATIONS,
        'assignments_sha256': artifacts['assignments.csv'], 'artifact_sha256': artifacts,
        'label_protocol': LABEL_PROTOCOL, 'labels': label_metadata(),
        'clients': counts, 'allocation': allocations,
        'source_verification': 'Full file and FP32 pixel SHA256 at creation; runtime size/mtime plus changed-file hashes.',
        'heldout_policy': 'All retained images of one domain for U; six source domains use fixed train/validation/test.',
        'exact_duplicate_images': int(frame.image_content_sha256.duplicated().sum()),
        'source_group_evidence': {
            'tcga': 'https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/',
            'tnbc': 'https://zenodo.org/records/1175282 (Slide_01..11 directories)',
            'pannuke': 'https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/',
            'fedfms_image_split': 'https://github.com/LIU-YUXI/FedFMS/blob/main/divide_val.py',
            'fedfms': 'https://papers.miccai.org/miccai-2024/paper/0366_paper.pdf'},
        'preparation_module_sha256': sha256_file(__file__),
    }
    write_json(output / 'manifest.json', manifest)
    return frame, manifest


def load_split(root, directory=None, verify_content=False):
    root = Path(root)
    directory = Path(directory) if directory is not None else DEFAULT_SPLIT_DIR
    path = directory / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Prepare Nuclei splits first: {path}; use tools/sam/prepare_nuclei_split.py')
    manifest = json.loads(path.read_text())
    if (manifest.get('status') != 'complete'
            or manifest.get('protocol') not in (SPLIT_PROTOCOL, LEGACY_SPLIT_PROTOCOL)):
        raise ValueError('Unsupported/incomplete Nuclei split')
    if (manifest['protocol'] == SPLIT_PROTOCOL
            and manifest.get('pannuke_policy') != 'seeded_random_images_without_foreground_stratification'):
        raise ValueError('Incorrect PanNuke random-image policy')
    if (manifest.get('client_order') != CLIENTS or manifest.get('patient_disjoint') is not False
            or manifest.get('patient_disjoint_clients') != GROUPED_CLIENTS):
        raise ValueError('Incorrect Nuclei identity/grouping claims')
    for name, digest in manifest['artifact_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe artifact path')
        if sha256_file(directory / name) != digest:
            raise ValueError(f'Nuclei split checksum mismatch: {name}')
    if manifest['assignments_sha256'] != manifest['artifact_sha256']['assignments.csv']:
        raise ValueError('Nuclei membership fingerprint mismatch')
    frame = pd.read_csv(directory / 'assignments.csv', dtype={'patient_id': str}, keep_default_na=False)
    validate_assignments(frame)
    if len(frame) != manifest['total_images']:
        raise ValueError('Nuclei count mismatch')
    for client, local in frame.groupby('client'):
        for folder in ('data_npy', 'label_npy'):
            if {p.name for p in (root / client / folder).glob('*.npy')} != set(local.filename):
                raise ValueError(f'Nuclei source membership changed: {client}/{folder}')
    for row in frame.itertuples(index=False):
        for kind, folder in (('image', 'data_npy'), ('label', 'label_npy')):
            source = root / row.client / folder / row.filename
            info = source.stat()
            if info.st_size != getattr(row, f'{kind}_bytes'):
                raise ValueError(f'Nuclei source size mismatch: {source}')
            if verify_content or info.st_mtime_ns != getattr(row, f'{kind}_mtime_ns'):
                if sha256_file(source) != getattr(row, f'{kind}_file_sha256'):
                    raise ValueError(f'Nuclei source checksum mismatch: {source}')
    return frame, manifest, path
