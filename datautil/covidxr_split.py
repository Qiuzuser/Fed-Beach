"""Audited four-source CXR manifests; original images/metadata are never edited.

Patient IDs are evidence, not a synonym for image IDs. QU needs an external
mapping for a strictly patient-disjoint benchmark. Missing identities remain
explicit and prevent the default training loader from claiming such a split.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn

from datautil.camelyon_split import sha256_file, write_json


PROTOCOL = 'covidxr_four_sources_audited_80_10_10_v1'
DEFAULT_DIRECTORY = 'splits/four_sources_audited_seed0_v1'
CLIENTS = ('QU', 'GZ', 'UMontreal', 'RSNA')
LABELS = (
    ('COVID-19', 'Non-COVID Pneumonia', 'Normal'),
    ('Normal', 'Pneumonia'),
    ('COVID-19 Pneumonia', 'Other Pneumonia', 'No Finding'),
    ('Normal', 'Abnormal without Lung Opacity', 'Lung Opacity'),
)
GLOBAL_LABELS = tuple(dict.fromkeys(label for group in LABELS for label in group))
SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([.8, .1, .1])
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg'}
FRONTAL_VIEWS = {'PA', 'AP', 'AP Supine', 'AP Erect'}
# Full view plus central and asymmetric crops; horizontal mirror is also queried.
CROPS = ((0., 0., 1., 1.), (.05, .05, .95, .95), (.1, .1, .9, .9),
         (.15, .15, .85, .85), (0., 0., .85, .85), (.15, 0., 1., .85),
         (0., .15, .85, 1.), (.15, .15, 1., 1.))
AUDIT_VERSION = 1
THUMB_SIZE = 128


def _sample_id(relative_path):
    return hashlib.sha256(relative_path.encode()).hexdigest()[:24]


def _gz_patient(filename):
    stem = Path(filename).stem
    match = re.match(r'^(person\d+)_', stem)
    if match:
        return 'GZ:' + match.group(1), 'filename_person_prefix'
    match = re.match(r'^((?:NORMAL2-)?IM-\d+)-', stem)
    if match:
        return 'GZ:' + match.group(1), 'filename_IM_series_prefix'
    return '', 'missing_patient_identifier'


def _safe_relative(root, path):
    relative = str(path.relative_to(root))
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Image escapes the source directory: {relative}')
    return relative


def read_inventory(root, patient_map=None):
    """Return eligible images and reasoned exclusions using named CSV columns."""
    root = Path(root)
    rows, excluded = [], []
    metadata_files = ['UMontreal/metadata.csv', 'RSNA/stage2_train_metadata.csv']

    def reject(source, relative, reason, **metadata):
        excluded.append(dict(source=source, relative_path=relative, reason=reason, **metadata))

    def add(source, path, label, patient, evidence, original_split='', **metadata):
        relative = _safe_relative(root, path)
        if not path.is_file():
            reject(source, relative, 'missing_image', **metadata)
            return
        stat = path.stat()
        rows.append(dict(sample_id=_sample_id(relative), source=source, client=CLIENTS.index(source),
                         relative_path=relative, label=label, label_name=LABELS[CLIENTS.index(source)][label],
                         patient_key=patient, patient_evidence=evidence, original_split=original_split,
                         file_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, **metadata))

    qu = root / 'QU/Lung Segmentation Data/Lung Segmentation Data'
    for split in ('Train', 'Val', 'Test'):
        for label, name in enumerate(('COVID-19', 'Non-COVID', 'Normal')):
            directory = qu / split / name / 'images'
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    add('QU', path, label, '', 'missing_patient_identifier', split)

    gz = root / 'GZ/chest_xray/chest_xray'
    for split in ('train', 'val', 'test'):
        for label, name in enumerate(('NORMAL', 'PNEUMONIA')):
            directory = gz / split / name
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    patient, evidence = _gz_patient(path.name)
                    add('GZ', path, label, patient, evidence, split)

    with (root / metadata_files[0]).open(newline='', encoding='utf-8-sig') as stream:
        for record in csv.DictReader(stream):
            finding = record['finding'].strip()
            filename = record['filename'].strip()
            relative = 'UMontreal/images/' + filename
            meta = dict(original_finding=finding, modality=record['modality'].strip(),
                        view=record['view'].strip(), pcr=record['RT_PCR_positive'].strip())
            reason = None
            if meta['modality'] != 'X-ray':
                reason = 'not_xray'
            elif meta['view'] not in FRONTAL_VIEWS:
                reason = 'not_frontal_view'
            elif not filename or not (root / relative).is_file():
                reason = 'missing_image'
            elif finding in ('', 'todo', 'Unknown'):
                reason = 'unresolved_finding'
            elif finding == 'Pneumonia':
                reason = 'pneumonia_etiology_unspecified'
            elif finding == 'No Finding':
                # A positive PCR can coexist with no radiographic finding.
                # Exclusion here is a conservative cohort rule, not a claim
                # that those metadata rows are incorrect or contradictory.
                if meta['pcr'].upper() == 'Y':
                    reason = 'no_finding_but_PCR_positive'
                else:
                    label = 2
            elif finding.startswith('Pneumonia/'):
                label = 0 if 'COVID-19' in finding.split('/') else 1
                if label == 1 and meta['pcr'].upper() == 'Y':
                    reason = 'other_pneumonia_but_PCR_positive'
                elif label == 0 and meta['pcr'].upper() == 'N':
                    reason = 'covid_finding_but_PCR_negative'
            else:
                reason = 'outside_pneumonia_and_no_finding_tasks'
            if not record['patientid'].strip():
                reason = 'missing_patient_identifier'
            if reason:
                reject('UMontreal', relative, reason, **meta)
                continue
            add('UMontreal', root / relative, label, 'UMontreal:' + record['patientid'].strip(),
                'metadata_patientid', **meta)

    rsna_classes = {'Normal': 0, 'No Lung Opacity / Not Normal': 1, 'Lung Opacity': 2}
    patients = {}
    with (root / metadata_files[1]).open(newline='', encoding='utf-8-sig') as stream:
        for record in csv.DictReader(stream):
            patient = record['patientId'].strip()
            label = rsna_classes[record['class'].strip()]
            if not patient:
                raise ValueError('RSNA row lacks patientId')
            if patient in patients and patients[patient] != label:
                raise ValueError('RSNA patient has conflicting classification labels')
            patients[patient] = label
    for patient, label in sorted(patients.items()):
        add('RSNA', root / 'RSNA/Training/Images' / (patient + '.png'), label,
            'RSNA:' + patient, 'metadata_patientId', 'original_labeled_pool')

    frame = pd.DataFrame(rows).fillna('').sort_values(['client', 'relative_path']).reset_index(drop=True)
    if not frame.relative_path.is_unique or not frame.sample_id.is_unique:
        raise ValueError('Multiple source records refer to the same image path')
    if patient_map:
        mapping = pd.read_csv(patient_map, dtype=str).fillna('')
        if not {'relative_path', 'patient_key', 'evidence'} <= set(mapping.columns):
            raise ValueError('Patient map needs relative_path, patient_key, evidence columns')
        if not mapping.relative_path.is_unique or (mapping.patient_key == '').any() or (mapping.evidence == '').any():
            raise ValueError('Patient map must have unique paths, nonempty patient IDs and evidence')
        if not set(mapping.relative_path) <= set(frame.relative_path):
            raise ValueError('Patient map references unknown or excluded images')
        lookup = mapping.set_index('relative_path')
        for i, row in frame.iterrows():
            if row.relative_path in lookup.index:
                mapped = lookup.loc[row.relative_path]
                if row.patient_key and row.patient_key != mapped.patient_key:
                    raise ValueError('Patient map contradicts an existing source identity')
                frame.loc[i, ['patient_key', 'patient_evidence']] = [mapped.patient_key, mapped.evidence]
    fingerprint = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    sources = {name: sha256_file(root / name) for name in metadata_files}
    if patient_map:
        sources[str(Path(patient_map).resolve())] = sha256_file(patient_map)
    exclusions = pd.DataFrame(excluded) if excluded else pd.DataFrame(columns=['source', 'relative_path', 'reason'])
    return frame, exclusions, dict(inventory_sha256=fingerprint, source_sha256=sources)


def _phash(gray):
    pixels = np.asarray(Image.fromarray(gray).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    values = dctn(pixels, norm='ortho')[:8, :8].reshape(-1)
    bits = values > np.median(values[1:])
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


def _crop(gray, rectangle):
    h, w = gray.shape
    x0, y0, x1, y1 = rectangle
    return gray[round(y0*h):round(y1*h), round(x0*w):round(x1*w)]


def _image_features(path):
    try:
        file_hash = sha256_file(path)
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            image.load()
            width, height = image.size
            pixel_hash = hashlib.sha256(f'{width}x{height}:'.encode() + image.tobytes()).hexdigest()
            gray = image.convert('L')
            thumb = np.array(gray.resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS))
        hashes = [_phash(_crop(thumb, box)) for box in CROPS]
        hashes += [_phash(np.fliplr(_crop(thumb, box))) for box in CROPS]
        return dict(file_sha256=file_hash, rgb_sha256=pixel_hash, width=width, height=height,
                    decode_error=''), thumb, hashes
    except (OSError, ValueError) as error:
        return dict(file_sha256='', rgb_sha256='', width=0, height=0,
                    decode_error=type(error).__name__ + ': ' + str(error)), np.zeros((THUMB_SIZE, THUMB_SIZE), np.uint8), [0] * (2 * len(CROPS))


def audit_images(root, output, workers=4, patient_map=None):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame, excluded, identity = read_inventory(root, patient_map)
    cache = output / 'image_audit.json'
    if cache.exists():
        audit = json.loads(cache.read_text())
        if audit['version'] != AUDIT_VERSION or audit['identity'] != identity:
            raise ValueError('Source inventory changed; use a new audit output directory')
        for filename, expected in audit['artifacts'].items():
            if sha256_file(output / filename) != expected:
                raise ValueError(f'Corrupt image audit artifact: {filename}')
        return pd.read_csv(output / 'inventory.csv', keep_default_na=False), audit
    if workers < 1:
        raise ValueError('workers must be positive')
    thumbs = np.lib.format.open_memmap(output / 'thumbnails.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(frame), THUMB_SIZE, THUMB_SIZE))
    hashes = np.zeros((len(frame), 2 * len(CROPS)), dtype=np.uint64)
    details = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(frame), 512):
            paths = (root / p for p in frame.iloc[start:start+512].relative_path)
            for i, (metadata, thumb, view_hashes) in enumerate(pool.map(_image_features, paths), start):
                details.append(metadata)
                thumbs[i] = thumb
                hashes[i] = view_hashes
            completed = len(details)
            if start == 0 or completed % 4096 == 0 or completed == len(frame):
                print(f'CXR image audit: {completed:,}/{len(frame):,} ({time.monotonic()-started:.1f}s)', flush=True)
    thumbs.flush()
    del thumbs
    np.save(output / 'perceptual_hashes.npy', hashes)
    frame = pd.concat([frame, pd.DataFrame(details)], axis=1)
    frame.to_csv(output / 'inventory.csv', index=False)
    excluded.to_csv(output / 'metadata_exclusions.csv', index=False)
    audit = dict(version=AUDIT_VERSION, identity=identity, images=len(frame),
                 source_counts=frame.source.value_counts().to_dict(),
                 unknown_patient_images=int((frame.patient_key == '').sum()),
                 decode_failures=int((frame.decode_error != '').sum()),
                 metadata_exclusion_counts=excluded.groupby(['source', 'reason']).size().rename('count').reset_index().to_dict('records'),
                 crops=CROPS, mirrored_queries=True,
                 artifacts={name: sha256_file(output / name) for name in
                            ('inventory.csv', 'metadata_exclusions.csv', 'thumbnails.npy', 'perceptual_hashes.npy')})
    write_json(cache, audit)
    return frame, audit


def _normal_vector(gray):
    image = Image.fromarray(gray).resize((64, 64), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float32)
    # Restrict validation to the image interior, reducing borders/text influence.
    values = values[3:-3, 3:-3].reshape(-1)
    values -= values.mean()
    norm = np.linalg.norm(values)
    return values / max(float(norm), 1e-8)


def find_duplicate_edges(frame, output):
    """Exact RGB/byte matches and conservative multiview perceptual candidates.

    Full hashes are indexed by four interleaved 16-bit slices. Querying Hamming
    radius 1 per slice retrieves every full/crop hash pair within distance 7.
    Pixel correlation rejects structurally different CXR lookalikes. Candidate
    matches are quarantine/grouping evidence, not proof of patient identity.
    """
    output = Path(output)
    edges_path, report_path = output / 'duplicate_edges.csv', output / 'duplicate_audit.json'
    inventory_hash = sha256_file(output / 'inventory.csv')
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report['inventory_sha256'] != inventory_hash or report['edges_sha256'] != sha256_file(edges_path):
            raise ValueError('Duplicate audit does not match inventory/edges')
        return pd.read_csv(edges_path, keep_default_na=False), report
    hashes = np.load(output / 'perceptual_hashes.npy', mmap_mode='r')
    thumbs = np.load(output / 'thumbnails.npy', mmap_mode='r')
    valid = np.flatnonzero(frame.decode_error.to_numpy() == '')
    edges = {}
    for column in ('file_sha256', 'rgb_sha256'):
        groups = frame.iloc[valid].groupby(column, sort=True).groups
        for digest, indices in groups.items():
            if not digest or len(indices) < 2:
                continue
            indices = sorted(indices)
            for j in indices[1:]:
                edges[(indices[0], j)] = dict(a=indices[0], b=j, kind='exact_' + column,
                                             correlation=1., hamming=0, view=0, query_index=indices[0])

    # Compute the same interleaved keys in bulk rather than 64 Python bit
    # operations for every one of the million crop/mirror queries.
    keys = np.zeros((*hashes.shape, 4), dtype=np.uint16)
    for part in range(4):
        for bit in range(16):
            keys[:, :, part] |= (((hashes >> (4*bit + part)) & 1) << bit).astype(np.uint16)
    tables = [defaultdict(list) for _ in range(4)]
    full_hashes = [int(hashes[i, 0]) for i in range(len(frame))]
    for i in valid:
        for table, key in zip(tables, keys[i, 0]):
            table[int(key)].append(int(i))
    vectors = np.stack([_normal_vector(thumbs[i]) for i in range(len(frame))])
    masks = [0] + [1 << bit for bit in range(16)]
    candidates_checked = 0
    started = time.monotonic()
    last_report = started
    for progress, i in enumerate(valid, 1):
        for view, h in enumerate(hashes[i]):
            h = int(h)
            candidates = set()
            for table, key in zip(tables, keys[i, view]):
                key = int(key)
                for mask in masks:
                    candidates.update(table.get(key ^ mask, ()))
            possible = [j for j in candidates if j != i and (h ^ full_hashes[j]).bit_count() <= 6
                        and (min(i, j), max(i, j)) not in edges]
            if not possible:
                continue
            crop = _crop(thumbs[i], CROPS[view % len(CROPS)])
            if view >= len(CROPS):
                crop = np.fliplr(crop)
            vec = _normal_vector(crop)
            correlations = vectors[possible] @ vec
            candidates_checked += len(possible)
            for j, corr in zip(possible, correlations):
                # A strict threshold avoids grouping merely similar chest anatomy.
                # The lower tier is deliberately quarantined, never called a verified duplicate.
                if corr >= .985:
                    key = (int(min(i, j)), int(max(i, j)))
                    edges[key] = dict(a=key[0], b=key[1], kind='near_duplicate_candidate',
                                      correlation=float(corr), hamming=(h ^ full_hashes[j]).bit_count(),
                                      view=int(view), query_index=int(i))
        if progress % 2000 == 0 or progress == len(valid) or time.monotonic()-last_report >= 30:
            print(f'CXR similarity audit: {progress:,}/{len(valid):,}; edges={len(edges):,}; '
                  f'{time.monotonic()-started:.1f}s', flush=True)
            last_report = time.monotonic()
    result = pd.DataFrame(list(edges.values()), columns=['a', 'b', 'kind', 'correlation', 'hamming', 'view', 'query_index'])
    result.to_csv(edges_path, index=False)
    pairs = result.copy()
    for side in ('a', 'b'):
        for column in ('source', 'relative_path', 'label_name', 'patient_key'):
            if column in frame:
                pairs[side + '_' + column] = frame.loc[result[side], column].to_numpy()
    pairs.to_csv(output / 'duplicate_pairs.csv', index=False)
    cross = result[result.apply(lambda row: frame.loc[int(row.a), 'source'] != frame.loc[int(row.b), 'source'], axis=1)] if len(result) else result
    report = dict(version=AUDIT_VERSION, inventory_sha256=inventory_hash,
                  edges_sha256=sha256_file(edges_path), edges=len(result), cross_source_edges=len(cross),
                  pairs_sha256=sha256_file(output / 'duplicate_pairs.csv'),
                  kinds=result.kind.value_counts().to_dict(), pixel_correlations_checked=candidates_checked,
                  method='SHA256 bytes/RGB; full + 7 crop + mirrored pHash radius6; interior NCC >=0.985',
                  limitation='Heuristic crop/resize screening cannot rule out all transformed duplicates or unknown same-patient images.')
    write_json(report_path, report)
    return result, report


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def clean_components(frame, edges):
    """Prefer original sources over QU copies; retain one within-source duplicate.

    QU is a compilation. Keep a matched family's original-source records and
    exclude all its QU records, including other known views of those patients.
    If two original sources share a family, quarantine that whole family rather
    than arbitrarily assigning its clinical provenance. Decisions never use
    model performance and do not delete any original files.
    """
    patients, images = UnionFind(len(frame)), UnionFind(len(frame))
    for _, indices in frame[frame.patient_key != ''].groupby('patient_key').groups.items():
        indices = list(indices)
        for i in indices[1:]:
            patients.union(indices[0], i)
    for row in edges.itertuples():
        patients.union(int(row.a), int(row.b))
        images.union(int(row.a), int(row.b))
    result = frame.copy()
    result['group_id'] = [f'family_{patients.find(i):07d}' for i in range(len(frame))]
    result['image_family'] = [f'image_{images.find(i):07d}' for i in range(len(frame))]
    result['exclusion_reason'] = np.where(result.decode_error == '', '', 'image_decode_failure')
    original_sources = result[result.source != 'QU'].groupby('group_id').source.nunique()
    result.loc[(result.source == 'QU') & result.group_id.isin(original_sources.index),
               'exclusion_reason'] = 'cross_source_copy_in_QU'
    conflicts = original_sources[original_sources > 1].index
    result.loc[result.group_id.isin(conflicts), 'exclusion_reason'] = 'cross_source_originals_ambiguous'
    remaining = result[result.exclusion_reason == '']
    duplicates = remaining[remaining.image_family.duplicated(keep=False)]
    for _, group in duplicates.groupby('image_family'):
        if group.label.nunique() > 1:
            result.loc[group.index, 'exclusion_reason'] = 'duplicate_family_label_conflict'
        elif len(group) > 1:
            # Stable choice: largest pixel area, then relative path.
            ordered = group.assign(area=group.width * group.height).sort_values(
                ['area', 'relative_path'], ascending=[False, True])
            result.loc[ordered.index[1:], 'exclusion_reason'] = 'within_source_duplicate_or_near_duplicate'
    return result


def _coverage_blockers(cleaned, labels=LABELS):
    retained = cleaned[cleaned.exclusion_reason == '']
    failures = {}
    for cid, names in enumerate(labels):
        counts = retained[retained.client == cid].groupby('label').group_id.nunique()
        counts = counts.reindex(range(len(names)), fill_value=0)
        if (counts < 6).any():
            failures[cid] = (f'{CLIENTS[cid]}: fewer than 6 independent groups in a class; '
                             f'cannot place at least 2 in each split. Counts={counts.tolist()}')
    return failures


def assign_groups(cleaned, seed=0, allow_partial=False, labels=LABELS):
    """80/10/10 soft target; require >=2 independent groups/class in each split."""
    frame = cleaned[cleaned.exclusion_reason == ''].copy()
    frame['split'] = ''
    failures = _coverage_blockers(cleaned, labels)
    if failures and not allow_partial:
        raise ValueError('; '.join(failures.values()))
    for cid, local in frame.groupby('client', sort=True):
        if cid in failures:
            continue  # Explicitly unassigned; never silently drop an empty class.
        nclasses = len(labels[int(cid)])
        groups = list(local.groupby('group_id', sort=True))
        counts = np.array([np.bincount(group.label.astype(int), minlength=nclasses) for _, group in groups])
        present = (counts > 0).astype(int)
        if (present.sum(axis=0) < 6).any():
            raise ValueError(f'{CLIENTS[int(cid)]}: fewer than 6 independent groups in a class; '
                             f'cannot place at least 2 in each split. Counts={present.sum(axis=0).tolist()}')
        totals = counts.sum(axis=0)
        target = RATIOS[:, None] * totals
        accumulated = np.zeros_like(target)
        choices = np.full(len(groups), -1, dtype=int)
        rng = np.random.default_rng(seed + int(cid))
        order = rng.permutation(len(groups)).tolist()
        order.sort(key=lambda i: float((counts[i] / totals).sum()), reverse=True)

        def score(values):
            # Per-class targets already imply the overall 80/10/10 target.
            # An additional overall deficit during greedy assignment biases
            # early classes toward train before later classes are considered.
            return float(np.square((values-target)/totals).sum())

        for i in order:
            costs = []
            for split in range(3):
                proposed = accumulated.copy()
                proposed[split] += counts[i]
                costs.append(score(proposed))
            split = int(np.argmin(costs))
            choices[i] = split
            accumulated[split] += counts[i]
        # Repair rare-class coverage without breaking any donor class coverage.
        for _ in range(6 * nclasses):
            coverage = np.stack([present[choices == split].sum(axis=0) for split in range(3)])
            missing = np.argwhere(coverage < 2)
            if not len(missing):
                break
            destination, label = missing[0]
            options = []
            for i in np.flatnonzero(present[:, label]):
                origin = choices[i]
                if origin == destination or (coverage[origin]-present[i] < 2).any():
                    continue
                proposed = accumulated.copy()
                proposed[origin] -= counts[i]
                proposed[destination] += counts[i]
                options.append((score(proposed), int(i), proposed))
            if not options:
                raise ValueError(f'{CLIENTS[int(cid)]}: cannot repair rare-class coverage without patient leakage')
            _, i, accumulated = min(options, key=lambda item: (item[0], item[1]))
            choices[i] = destination
        for (_, group), split in zip(groups, choices):
            frame.loc[group.index, 'split'] = SPLITS[int(split)]
    validate_assignments(frame, allow_partial=allow_partial, labels=labels)
    return frame


def validate_assignments(frame, allow_partial=False, labels=LABELS, require_coverage=True):
    if frame.empty or not frame.sample_id.is_unique or not frame.relative_path.is_unique:
        raise ValueError('Assignments must contain unique image paths/IDs')
    valid_splits = set(SPLITS) | ({''} if allow_partial else set())
    if (not set(frame.source) <= set(CLIENTS)
            or (not allow_partial and set(frame.source) != set(CLIENTS))
            or not set(frame.split) <= valid_splits):
        raise ValueError('Assignments must contain all four clients and valid splits')
    for column in ('group_id', 'image_family', 'rgb_sha256', 'file_sha256'):
        if (frame.groupby(column).split.nunique() > 1).any() or (frame.groupby(column).source.nunique() > 1).any():
            raise ValueError(f'Cross-split/source leakage: {column}')
    known = frame[frame.patient_key != '']
    if (known.groupby('patient_key').split.nunique() > 1).any() or (known.groupby('patient_key').source.nunique() > 1).any():
        raise ValueError('Patient leakage across sources or splits')
    if not require_coverage:
        return
    for cid, names in enumerate(labels):
        if allow_partial and (frame.loc[frame.client == cid, 'split'] == '').all():
            continue
        if (frame.loc[frame.client == cid, 'split'] == '').any():
            raise ValueError('A client cannot be partially assigned')
        for split in SPLITS:
            local = frame[(frame.client == cid) & (frame.split == split)]
            if set(local.label) != set(range(len(names))):
                raise ValueError(f'Missing class in {CLIENTS[cid]} {split}')
            if (local.groupby('label').group_id.nunique() < 2).any():
                raise ValueError(f'Fewer than two independent groups/class in {CLIENTS[cid]} {split}')


def _summary(frame, labels=LABELS):
    return {name: {split: dict(images=len(part), groups=int(part.group_id.nunique()),
                              known_patients=int(part.loc[part.patient_key != '', 'patient_key'].nunique()),
                              images_without_patient_id=int((part.patient_key == '').sum()),
                              classes={labels[cid][int(k)]: int(v) for k, v in part.label.value_counts().sort_index().items()})
                         for split in SPLITS for part in [frame[(frame.client == cid) & (frame.split == split)]]}
            for cid, name in enumerate(CLIENTS)}


def prepare_split(root, output, frame, audit, edges, duplicate_audit, seed=0):
    output = Path(output)
    if (output / 'manifest.json').exists():
        existing = json.loads((output / 'manifest.json').read_text())
        if (existing['protocol'] != PROTOCOL or existing['split_seed'] != seed
                or existing['audit_sha256'] != sha256_file(output / 'image_audit.json')
                or existing['duplicate_audit_sha256'] != sha256_file(output / 'duplicate_audit.json')
                or existing['assignments_sha256'] != sha256_file(output / 'assignments.csv')):
            raise ValueError('Existing CXR split differs; use a new output directory')
        validate_assignments(pd.read_csv(output / 'assignments.csv', keep_default_na=False), allow_partial=True)
        print(f'Existing fixed CXR split retained: {output / "manifest.json"}', flush=True)
        return existing
    cleaned = clean_components(frame, edges)
    cleaned.to_csv(output / 'cleaning_decisions.csv', index=False)
    assignments = assign_groups(cleaned, seed, allow_partial=True)
    assignments.to_csv(output / 'assignments.csv', index=False)
    assignments[assignments.split == ''].to_csv(output / 'unassigned.csv', index=False)
    for cid, name in enumerate(CLIENTS):
        directory = output / name
        directory.mkdir(exist_ok=True)
        for split in SPLITS:
            assignments[(assignments.client == cid) & (assignments.split == split)].to_csv(directory / f'{split}.csv', index=False)
    unresolved = assignments[assignments.patient_key == '']
    unresolved[['sample_id', 'source', 'relative_path', 'group_id', 'split']].to_csv(output / 'unresolved_patient_ids.csv', index=False)
    blockers = list(_coverage_blockers(cleaned).values())
    if len(unresolved):
        blockers.append(f'{len(unresolved)} retained images have no verifiable patient identifier; image families cannot establish patient isolation')
    manifest = dict(protocol=PROTOCOL, split_seed=seed, clients=list(CLIENTS), client_labels=[list(x) for x in LABELS],
                    target_ratios=RATIOS.tolist(), summary=_summary(assignments),
                    unassigned_images_by_source=assignments[assignments.split == ''].source.value_counts().to_dict(),
                    retained_class_counts=assignments.groupby(['source', 'label_name']).size().rename('images').reset_index().to_dict('records'),
                    ready_for_strict_patient_training=not blockers, blockers=blockers,
                    assignments_sha256=sha256_file(output / 'assignments.csv'),
                    inventory_sha256=sha256_file(output / 'inventory.csv'), source_sha256=audit['identity']['source_sha256'],
                    audit_sha256=sha256_file(output / 'image_audit.json'),
                    duplicate_audit_sha256=sha256_file(output / 'duplicate_audit.json'),
                    excluded_after_image_audit=cleaned.loc[cleaned.exclusion_reason != '', 'exclusion_reason'].value_counts().to_dict(),
                    metadata_exclusions=audit['metadata_exclusion_counts'], duplicate_audit=duplicate_audit,
                    patient_evidence_counts=assignments.patient_evidence.value_counts().to_dict(),
                    known_patient_overlap=0, retained_duplicate_edge_overlap=0,
                    cross_source_policy='prefer_original_sources_over_QU; quarantine families shared by multiple original sources',
                    held_out_policy='all retained images of held-out source; excluded/quarantined originals are never evaluated',
                    limitation='Image similarity screening is heuristic; QU image IDs are not patient IDs. GZ IM prefixes are conservative filename-based groups, not independently verified hospital patient IDs.')
    write_json(output / 'manifest.json', manifest)
    lines = ['# 四源胸片清理与固定划分', '', f'协议：`{PROTOCOL}`；划分种子：{seed}。',
             '原始图像不移动、不删除、不修改。排除只作用于清单。',
             '来源：QU、GZ、UMontreal、RSNA；Pakistani 不参与本协议。',
             '保留完整患者/候选图像家族，按类别数量接近80/10/10；每类每集合至少2个独立分组。',
             '跨源匹配优先保留有患者记录的原始来源，排除QU侧整个已知患者/图像家族；多个原始来源重叠则整家族隔离。',
             '同源重复家族保留最高分辨率代表，标签冲突家族隔离。缺类客户端保留在unassigned.csv，不生成虚假的完整划分。',
             'UMontreal仅正位X-ray；保留COVID-19肺炎、病因明确的其他肺炎、未明确PCR阳性的No Finding；隔离其他记录并逐条记录原因。',
             'No Finding表示未见影像异常，不承诺PCR阴性，也不直接等同于其他来源的Normal。', '',
             '| 客户端 | 集合 | 图像 | 独立分组 | 无患者ID图像 | 各类数量 |',
             '|---|---|---:|---:|---:|---|']
    for source, parts in manifest['summary'].items():
        for split, counts in parts.items():
            lines.append(f'| {source} | {split} | {counts["images"]} | {counts["groups"]} | '
                         f'{counts["images_without_patient_id"]} | {counts["classes"]} |')
    lines += ['', f'未完成划分的图像：{manifest["unassigned_images_by_source"]}',
              '', '## 需要明确的限制', '', *['- ' + b for b in blockers],
              '- 近重复筛查覆盖字节、解码RGB、缩放、预设裁剪和镜像；不能保证发现任意变换后的所有重复。',
              '- U只使用留出源清理后的全部图像，隔离的原图不能重新加入U。',
              '- No Finding样本很少；即使所有集合含该类，BACC仍可能有较大统计波动。',
              '- 缺类或缺失患者标识时默认训练入口拒绝启动；需要解决这些问题才能正式训练。', '']
    (output / 'README.md').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)
    return manifest


def load_split(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / DEFAULT_DIRECTORY
    path = output / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError(f'Missing four-source audit: {path}. Run tools/prepare_covidxr_split.py first')
    manifest = json.loads(path.read_text())
    if manifest.get('protocol') != PROTOCOL or manifest['clients'] != list(CLIENTS) or manifest['client_labels'] != [list(x) for x in LABELS]:
        raise ValueError('Incompatible CXR split/label protocol')
    for name, digest in manifest['source_sha256'].items():
        if sha256_file(root / name) != digest:
            raise ValueError('CXR source metadata/patient map changed')
    for filename, key in [('assignments.csv', 'assignments_sha256'), ('inventory.csv', 'inventory_sha256'),
                          ('image_audit.json', 'audit_sha256'), ('duplicate_audit.json', 'duplicate_audit_sha256')]:
        if sha256_file(output / filename) != manifest[key]:
            raise ValueError(f'CXR audited artifact changed: {filename}')
    frame = pd.read_csv(output / 'assignments.csv', keep_default_na=False)
    validate_assignments(frame, allow_partial=True)
    if _summary(frame) != manifest['summary']:
        raise ValueError('CXR manifest summary disagrees with membership')
    if not manifest['ready_for_strict_patient_training'] or (frame.patient_key == '').any() or (frame.split == '').any():
        raise ValueError('CXR class coverage or patient isolation is unresolved: ' + '; '.join(manifest['blockers'])
                         + f'. See {output / "unresolved_patient_ids.csv"}')
    validate_assignments(frame)
    for row in frame.itertuples():
        image = root / row.relative_path
        _safe_relative(root, image)
        stat = image.stat()
        if stat.st_size != row.file_bytes or stat.st_mtime_ns != row.mtime_ns:
            raise ValueError(f'Image changed after CXR audit: {row.relative_path}')
    return frame, manifest, path.resolve()
