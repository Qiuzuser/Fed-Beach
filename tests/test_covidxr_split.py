"""CXR source semantics, transformed duplicates, grouping, manifests and LOO."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from datautil.covidxr_split import (
    CLIENTS, LABELS, PROTOCOL, _gz_patient, _image_features, read_inventory,
    audit_images, find_duplicate_edges, clean_components, assign_groups,
    validate_assignments, prepare_split, load_split,
)
from datautil.prepare_data import fed_covidxr, fed_covidxr_w, COVIDXR_GLOBAL_LABELS
from util.evalandprint import _experiment_fingerprint


def artificial_frame(per_class=20):
    rows = []
    for cid, source in enumerate(CLIENTS):
        for label, name in enumerate(LABELS[cid]):
            for i in range(per_class):
                key = f'{source}:{label}:{i}'
                digest = hashlib.sha256(key.encode()).hexdigest()
                rows.append(dict(sample_id=key, source=source, client=cid, label=label,
                                 label_name=name, patient_key=key, patient_evidence='fixture_patient',
                                 relative_path=key + '.png', rgb_sha256=digest, file_sha256=digest,
                                 group_id=key, image_family=key, decode_error='', exclusion_reason='',
                                 width=128, height=128))
    return pd.DataFrame(rows)


class GroupingTests(unittest.TestCase):
    def test_patient_filename_groups_keep_views_together(self):
        self.assertEqual(_gz_patient('person123_bacteria_11.jpeg')[0],
                         _gz_patient('person123_virus_22.jpeg')[0])
        self.assertEqual(_gz_patient('NORMAL2-IM-1234-0001.jpeg')[0],
                         _gz_patient('NORMAL2-IM-1234-0001-0002.jpeg')[0])
        self.assertNotEqual(_gz_patient('IM-1234-0001.jpeg')[0],
                            _gz_patient('NORMAL2-IM-1234-0001.jpeg')[0])
        self.assertEqual(_gz_patient('anonymous123.jpg')[0], '')

    def test_split_is_fixed_balanced_and_patient_disjoint(self):
        frame = artificial_frame()
        result = assign_groups(frame)
        validate_assignments(result)
        repeated = assign_groups(frame.sample(frac=1, random_state=19))
        self.assertEqual(result.set_index('sample_id').split.to_dict(),
                         repeated.set_index('sample_id').split.to_dict())
        for (_, _), group in result.groupby(['client', 'label']):
            self.assertEqual(group.split.value_counts().to_dict(),
                             {'train': 16, 'validation': 2, 'test': 2})

    def test_rare_class_gets_two_groups_in_each_evaluation_set(self):
        result = assign_groups(artificial_frame(per_class=8))
        for (_, _), group in result.groupby(['client', 'label']):
            self.assertEqual(group.split.value_counts().to_dict(),
                             {'train': 4, 'validation': 2, 'test': 2})

    def test_unequal_singleton_classes_each_keep_eighty_ten_ten(self):
        frame = artificial_frame(per_class=50)
        frame = frame[[int(row.sample_id.rsplit(':', 1)[1]) < (30 + 10*row.label)
                       for row in frame.itertuples()]]
        result = assign_groups(frame)
        for (_, _), group in result.groupby(['client', 'label']):
            n = len(group)
            self.assertEqual(group.split.value_counts().to_dict(),
                             {'train': n*8//10, 'validation': n//10, 'test': n//10})

    def test_insufficient_patients_cannot_silently_produce_a_missing_class(self):
        with self.assertRaisesRegex(ValueError, 'fewer than 6 independent groups'):
            assign_groups(artificial_frame(per_class=5))

    def test_cross_source_match_keeps_original_and_excludes_whole_qu_patient(self):
        frame = artificial_frame(per_class=8)
        qu = frame.index[frame.source == 'QU'][:2]
        gz = frame.index[frame.source == 'GZ'][:2]
        frame.loc[qu[1], 'patient_key'] = frame.loc[qu[0], 'patient_key']
        frame.loc[gz[1], 'patient_key'] = frame.loc[gz[0], 'patient_key']
        edges = pd.DataFrame([dict(a=qu[0], b=gz[0], kind='near_duplicate_candidate')])
        result = clean_components(frame, edges)
        self.assertTrue((result.loc[qu, 'exclusion_reason'] == 'cross_source_copy_in_QU').all())
        self.assertTrue((result.loc[gz, 'exclusion_reason'] == '').all())
        self.assertEqual(int((result.exclusion_reason != '').sum()), 2)

    def test_two_original_sources_share_family_are_quarantined(self):
        frame = artificial_frame(per_class=8)
        gz = frame.index[frame.source == 'GZ'][:2]
        rsna = frame.index[frame.source == 'RSNA'][0]
        frame.loc[gz[1], 'patient_key'] = frame.loc[gz[0], 'patient_key']
        result = clean_components(frame, pd.DataFrame([dict(a=gz[0], b=rsna)]))
        self.assertTrue((result.loc[[*gz, rsna], 'exclusion_reason'] == 'cross_source_originals_ambiguous').all())

    def test_partial_preparation_leaves_missing_class_client_explicitly_unassigned(self):
        frame = artificial_frame()
        frame.loc[(frame.source == 'QU') & (frame.label == 1), 'exclusion_reason'] = 'cross_source_copy_in_QU'
        with self.assertRaisesRegex(ValueError, 'fewer than 6 independent groups'):
            assign_groups(frame)
        result = assign_groups(frame, allow_partial=True)
        self.assertTrue((result.loc[result.source == 'QU', 'split'] == '').all())
        self.assertFalse((result.loc[result.source != 'QU', 'split'] == '').any())
        validate_assignments(result, allow_partial=True)
        with self.assertRaises(ValueError):
            validate_assignments(result)

    def test_same_source_duplicate_keeps_one_but_conflicting_labels_are_quarantined(self):
        frame = artificial_frame(per_class=8)
        edges = pd.DataFrame([dict(a=0, b=1, kind='exact_rgb_sha256')])
        result = clean_components(frame, edges)
        self.assertEqual(int((result.exclusion_reason == 'within_source_duplicate_or_near_duplicate').sum()), 1)
        frame.loc[1, 'label'] = 1
        result = clean_components(frame, edges)
        self.assertTrue((result.loc[[0, 1], 'exclusion_reason'] == 'duplicate_family_label_conflict').all())

    def test_validator_rejects_same_patient_and_pixels_crossing_splits(self):
        valid = assign_groups(artificial_frame())
        train = valid.index[valid.split == 'train'][0]
        test = valid.index[valid.split == 'test'][0]
        for column in ('patient_key', 'rgb_sha256', 'group_id'):
            with self.subTest(column=column):
                changed = valid.copy()
                changed.loc[test, column] = changed.loc[train, column]
                with self.assertRaisesRegex(ValueError, 'leakage'):
                    validate_assignments(changed)

    def test_all_folds_and_training_seeds_reuse_membership_and_exclude_target(self):
        frame = assign_groups(artificial_frame())
        manifest = dict(protocol=PROTOCOL, split_seed=0, assignments_sha256='fixed_membership')
        before = _experiment_fingerprint(SimpleNamespace(dataset='fed_covidxr'))
        for seed in (0, 71):
            for fold in range(4):
                args = SimpleNamespace(root_dir='/unused', seed=seed, batch=32, unseen_client=fold,
                                       dataset='fed_covidxr')
                with patch('datautil.covidxr_split.load_split',
                           return_value=(frame, manifest, Path('/unused/manifest.json'))):
                    loaders = fed_covidxr(args)
                    pooled = fed_covidxr_w(args)
                self.assertEqual(args.n_clients, 4)
                self.assertEqual(args.dataset_split_fingerprint, 'fixed_membership')
                self.assertNotEqual(before, _experiment_fingerprint(args))
                self.assertTrue(all(group[fold] is None for group in loaders))
                expected_unseen = set(frame[frame.client == fold].sample_id)
                self.assertEqual(set(args.unseen_data.dataset.sample_ids), expected_unseen)
                expected_pool = frame[(frame.client != fold) & (frame.split == 'train')]
                self.assertEqual(set(pooled.sample_ids), set(expected_pool.sample_id))
                self.assertFalse(set(pooled.sample_ids) & expected_unseen)
                self.assertEqual(pooled.labels, [COVIDXR_GLOBAL_LABELS.index(LABELS[row.client][row.label])
                                                for row in expected_pool.itertuples()])
                for cid in range(4):
                    if cid == fold:
                        continue
                    for split, group in zip(('train', 'validation', 'test'), loaders):
                        expected = frame[(frame.client == cid) & (frame.split == split)]
                        self.assertEqual(group[cid].dataset.sample_ids, expected.sample_id.tolist())


class SourceAndAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image_number = 0
        self.records = []
        for split in ('Train', 'Val', 'Test'):
            for cls in ('COVID-19', 'Non-COVID', 'Normal'):
                for i in range(3):
                    self.image(f'QU/Lung Segmentation Data/Lung Segmentation Data/{split}/{cls}/images/{i}.png')
        for split in ('train', 'val', 'test'):
            for label, cls in enumerate(('NORMAL', 'PNEUMONIA')):
                for i in range(3):
                    patient = ('train', 'val', 'test').index(split) * 3 + i
                    filename = f'IM-{patient:04d}-0001.png' if label == 0 else f'person{patient}_bacteria_1.png'
                    self.image(f'GZ/chest_xray/chest_xray/{split}/{cls}/{filename}')
        for finding in ('No Finding', 'Pneumonia/Viral/COVID-19', 'Pneumonia/Bacterial'):
            for i in range(9):
                self.um_record(finding=finding)
        self.um_record(finding='No Finding', RT_PCR_positive='Y')
        self.um_record(finding='Pneumonia')
        self.um_record(finding='Tuberculosis')
        self.um_record(modality='CT')
        self.um_record(view='L')
        self.um_record(finding='todo')
        self.write_um()
        rsna = []
        for label, name in enumerate(('Normal', 'No Lung Opacity / Not Normal', 'Lung Opacity')):
            for i in range(9):
                key = f'{label}-{i}'
                self.image(f'RSNA/Training/Images/{key}.png')
                rsna.append(dict(patientId=key, **{'class': name}))
        # Multiple boxes refer to one patient/image.
        rsna.append(rsna[-1])
        self.csv(self.root / 'RSNA/stage2_train_metadata.csv', rsna)

    def image(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.random.default_rng(self.image_number).integers(0, 256, (24, 24), dtype=np.uint8)
        Image.fromarray(pixels).resize((128, 128), Image.Resampling.BICUBIC).save(path)
        self.image_number += 1

    def csv(self, path, rows):
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def um_record(self, **changes):
        i = len(self.records)
        row = dict(patientid=str(i), filename=f'{i}.png', finding='Pneumonia/Viral/COVID-19',
                   modality='X-ray', view='PA', RT_PCR_positive='', clinical_notes='quoted, CSV, fields')
        row.update(changes)
        self.image('UMontreal/images/' + row['filename'])
        self.records.append(row)

    def write_um(self):
        self.csv(self.root / 'UMontreal/metadata.csv', self.records)

    def test_named_csv_fields_and_explicit_exclusion_reasons(self):
        frame, excluded, _ = read_inventory(self.root)
        self.assertEqual(frame.source.value_counts().to_dict(), {'QU': 27, 'UMontreal': 27, 'RSNA': 27, 'GZ': 18})
        self.assertEqual(set(excluded.reason), {'no_finding_but_PCR_positive', 'pneumonia_etiology_unspecified',
                                               'outside_pneumonia_and_no_finding_tasks', 'not_xray',
                                               'not_frontal_view', 'unresolved_finding'})
        self.assertTrue((frame[frame.source == 'QU'].patient_key == '').all())
        self.assertFalse((frame[frame.source != 'QU'].patient_key == '').any())
        self.assertEqual(set(frame[frame.source == 'UMontreal'].label), {0, 1, 2})

    def test_patient_mapping_requires_evidence_and_cannot_override_known_identity(self):
        frame, _, _ = read_inventory(self.root)
        path = self.root / 'map.csv'
        qu = frame[frame.source == 'QU'].iloc[0]
        self.csv(path, [dict(relative_path=qu.relative_path, patient_key='source:patient1', evidence='original manifest')])
        mapped, _, _ = read_inventory(self.root, path)
        self.assertEqual(mapped.loc[mapped.sample_id == qu.sample_id, 'patient_key'].iloc[0], 'source:patient1')
        known = frame[frame.source == 'GZ'].iloc[0]
        self.csv(path, [dict(relative_path=known.relative_path, patient_key='wrong', evidence='unsupported')])
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            read_inventory(self.root, path)

    def test_prepared_manifest_blocks_unknown_patients_and_detects_membership_changes(self):
        output = self.root / 'audit'
        with contextlib.redirect_stdout(io.StringIO()):
            frame, audit = audit_images(self.root, output, workers=1)
            edges, duplicate_audit = find_duplicate_edges(frame, output)
            manifest = prepare_split(self.root, output, frame, audit, edges, duplicate_audit)
            again = prepare_split(self.root, output, frame, audit, edges, duplicate_audit)
        self.assertEqual(manifest, again)
        self.assertFalse(manifest['ready_for_strict_patient_training'])
        with self.assertRaisesRegex(ValueError, 'patient isolation is unresolved'):
            load_split(self.root, output)
        path = output / 'assignments.csv'
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            load_split(self.root, output)

    def test_complete_verified_patient_mapping_allows_loader(self):
        frame, _, _ = read_inventory(self.root)
        mapping = self.root / 'patient_map.csv'
        self.csv(mapping, [dict(relative_path=row.relative_path, patient_key='QU:patient:' + row.sample_id,
                                evidence='verified fixture mapping') for row in frame[frame.source == 'QU'].itertuples()])
        output = self.root / 'verified'
        with contextlib.redirect_stdout(io.StringIO()):
            frame, audit = audit_images(self.root, output, workers=1, patient_map=mapping)
            edges, duplicate_audit = find_duplicate_edges(frame, output)
            manifest = prepare_split(self.root, output, frame, audit, edges, duplicate_audit)
        loaded, _, _ = load_split(self.root, output)
        self.assertTrue(manifest['ready_for_strict_patient_training'])
        self.assertEqual(len(loaded), len(frame))
        self.assertEqual(loaded.groupby(['client', 'split']).label.nunique().tolist(), [3, 3, 3, 2, 2, 2, 3, 3, 3, 3, 3, 3])
        image = self.root / loaded.iloc[0].relative_path
        image.write_bytes(image.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'Image changed'):
            load_split(self.root, output)


class TransformedDuplicateTests(unittest.TestCase):
    def test_reencoding_resize_crop_and_mirror_are_detected(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temporary)
            rng = np.random.default_rng(42)
            source = Image.fromarray(rng.integers(0, 256, (12, 12), dtype=np.uint8)).resize((256, 256), Image.Resampling.BICUBIC)
            variants = [source, source, source.resize((384, 384)), source.crop((26, 26, 230, 230)), source.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                        Image.fromarray(np.random.default_rng(50).integers(0, 256, (128, 128), dtype=np.uint8))]
            records, thumbs, hashes = [], [], []
            for i, image in enumerate(variants):
                path = output / f'{i}.png'
                image.save(path, compress_level=i)
                record, thumb, phashes = _image_features(path)
                records.append(dict(sample_id=str(i), source='QU' if i == 0 else 'GZ', **record))
                thumbs.append(thumb)
                hashes.append(phashes)
            frame = pd.DataFrame(records)
            frame.to_csv(output / 'inventory.csv', index=False)
            np.save(output / 'thumbnails.npy', np.stack(thumbs))
            np.save(output / 'perceptual_hashes.npy', np.array(hashes, dtype=np.uint64))
            edges, report = find_duplicate_edges(frame, output)
            connected = set(edges.a) | set(edges.b)
            self.assertTrue(set(range(5)) <= connected)
            self.assertNotIn(5, connected)
            self.assertGreater(report['cross_source_edges'], 0)
            self.assertNotEqual(records[0]['file_sha256'], records[1]['file_sha256'])
            self.assertEqual(records[0]['rgb_sha256'], records[1]['rgb_sha256'])


if __name__ == '__main__':
    unittest.main()
