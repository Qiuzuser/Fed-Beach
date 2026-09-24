"""Patient/content leakage, persisted membership and held-out hospital checks."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
from PIL import Image

from datautil.camelyon_split import (
    DEFAULT_DIRECTORY, PROTOCOL, SPLITS, _rgb_hash, assign_patients,
    audit_images, load_split, prepare_split, read_metadata, validate_assignments,
)
from datautil.prepare_data import fed_camelyon17, fed_camelyon17_w
from util.evalandprint import _experiment_fingerprint


def frame_fixture(centers=1, patients=10):
    rows = []
    for center in range(centers):
        for patient in range(patients):
            for label in (0, 1):
                sample = len(rows)
                rows.append(dict(sample_id=sample, center=center, patient=center * 100 + patient,
                                 node=label, x_coord=sample, y_coord=0, slide=sample,
                                 tumor=label, split=sample % 2,
                                 relative_path=f'patches/{sample}.png',
                                 rgb_sha256=hashlib.sha256(str(sample).encode()).hexdigest()))
    return pd.DataFrame(rows)


class PatientAssignmentTests(unittest.TestCase):
    def test_equal_size_patients_meet_80_10_10_and_are_order_independent(self):
        source = frame_fixture()
        result = assign_patients(source)
        self.assertEqual([int((result.split == s).sum()) for s in SPLITS], [16, 2, 2])
        self.assertEqual(result.groupby('patient').split.nunique().max(), 1)
        repeated = assign_patients(source.sample(frac=1, random_state=42))
        self.assertEqual(result.set_index('sample_id').split.to_dict(),
                         repeated.set_index('sample_id').split.to_dict())

    def test_small_hospital_preserves_patients_instead_of_forcing_ratios(self):
        result = assign_patients(frame_fixture(patients=3))
        self.assertEqual([int((result.split == s).sum()) for s in SPLITS], [2, 2, 2])
        validate_assignments(result)

    def test_duplicate_rgb_connects_different_patients(self):
        source = frame_fixture(patients=5)
        source.loc[2, 'rgb_sha256'] = source.loc[0, 'rgb_sha256']
        result = assign_patients(source)
        self.assertEqual(result.loc[0, 'split'], result.loc[2, 'split'])
        self.assertEqual(result.loc[0, 'split'], result.loc[3, 'split'])
        validate_assignments(result)

    def test_cross_hospital_duplicate_content_fails_closed(self):
        source = frame_fixture(centers=2, patients=3)
        source.loc[6, 'rgb_sha256'] = source.loc[0, 'rgb_sha256']
        with self.assertRaisesRegex(ValueError, 'crosses hospitals'):
            assign_patients(source)

    def test_patient_and_rgb_leakage_are_rejected(self):
        valid = assign_patients(frame_fixture(patients=4))
        bad = valid.copy()
        bad.loc[0, 'split'] = next(s for s in SPLITS if s != bad.loc[0, 'split'])
        with self.assertRaisesRegex(ValueError, 'Patient leakage'):
            validate_assignments(bad)
        bad = valid.copy()
        other = bad.index[bad.split != bad.loc[0, 'split']][0]
        bad.loc[other, 'rgb_sha256'] = bad.loc[0, 'rgb_sha256']
        with self.assertRaisesRegex(ValueError, 'RGB image leakage'):
            validate_assignments(bad)

    def test_unrealizable_three_way_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'independent patient groups'):
            assign_patients(frame_fixture(patients=2))

    def test_checkpoint_identity_binds_actual_membership(self):
        args = SimpleNamespace(dataset='fed_camelyon17')
        legacy = _experiment_fingerprint(args)
        args.dataset_split_protocol = PROTOCOL
        args.dataset_split_fingerprint = 'first assignment'
        current = _experiment_fingerprint(args)
        self.assertNotEqual(legacy, current)
        args.dataset_split_fingerprint = 'changed assignment'
        self.assertNotEqual(current, _experiment_fingerprint(args))


class PersistedSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'camelyon17_v1.0'
        self.root.mkdir()
        source = frame_fixture(centers=5, patients=3).drop(columns=['relative_path', 'rgb_sha256'])
        source.set_index('sample_id').to_csv(self.root / 'metadata.csv')
        self.original_metadata = (self.root / 'metadata.csv').read_bytes()
        frame = read_metadata(self.root)
        for row in frame.itertuples():
            path = self.root / row.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (96, 96), (row.sample_id, 10, 20)).save(path)
        self.output = self.root / DEFAULT_DIRECTORY
        with contextlib.redirect_stdout(io.StringIO()):
            self.frame, audit = audit_images(self.root, self.output, workers=2)
            self.manifest = prepare_split(self.frame, audit, self.output)

    def test_real_images_are_audited_and_original_metadata_is_untouched(self):
        frame, manifest, _ = load_split(self.root)
        self.assertEqual(len(frame), 30)
        self.assertEqual(manifest['audit']['images_scanned'], 30)
        self.assertEqual(manifest['audit']['rgb_content_overlap'], 0)
        self.assertEqual((self.root / 'metadata.csv').read_bytes(), self.original_metadata)
        for center in range(5):
            for split in SPLITS:
                subset = pd.read_csv(self.output / f'hospital_{center}' / f'{split}.csv')
                self.assertEqual(len(subset), 2)

    def test_rgb_hash_ignores_encoding_and_alpha_unseen_by_the_model(self):
        png = self.root / 'rgb.png'
        rgba = self.root / 'rgba.png'
        Image.new('RGB', (96, 96), (1, 2, 3)).save(png, compress_level=0)
        Image.new('RGBA', (96, 96), (1, 2, 3, 90)).save(rgba, compress_level=9)
        self.assertNotEqual(png.read_bytes(), rgba.read_bytes())
        self.assertEqual(_rgb_hash(png), _rgb_hash(rgba))

    def test_all_folds_and_training_seeds_reuse_membership_and_exclude_unseen(self):
        seen_membership = {}
        for fold in range(5):
            args = SimpleNamespace(root_dir=self.tmp.name, unseen_client=fold, batch=32, seed=fold * 19)
            with contextlib.redirect_stdout(io.StringIO()):
                loaders = fed_camelyon17(args)
            self.assertEqual(args.dataset_split_protocol, PROTOCOL)
            self.assertEqual(args.dataset_split_fingerprint, self.manifest['assignments_sha256'])
            self.assertEqual(len(args.unseen_data.dataset), 6)
            unseen_patients = set(args.unseen_data.dataset.patient_ids)
            for center in range(5):
                if center == fold:
                    self.assertTrue(all(group[center] is None for group in loaders))
                    continue
                for split, group in zip(SPLITS, loaders):
                    dataset = group[center].dataset
                    self.assertFalse(unseen_patients & set(dataset.patient_ids))
                    key = center, split
                    self.assertEqual(seen_membership.setdefault(key, dataset.sample_ids), dataset.sample_ids)
            pooled = fed_camelyon17_w(args)
            expected = {sample for loader in loaders[0] if loader is not None
                        for sample in loader.dataset.sample_ids}
            self.assertEqual(set(pooled.sample_ids), expected)
            self.assertFalse(unseen_patients & set(pooled.patient_ids))

    def test_modified_metadata_or_membership_is_rejected(self):
        path = self.output / 'assignments.csv'
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'membership changed'):
            load_split(self.root)
        path.write_bytes(original)
        metadata = pd.read_csv(self.root / 'metadata.csv', index_col=0)
        metadata.loc[0, 'tumor'] = 1
        metadata.to_csv(self.root / 'metadata.csv')
        with self.assertRaisesRegex(ValueError, 'metadata changed'):
            load_split(self.root)

    def test_missing_manifest_does_not_silently_fall_back_to_wilds(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Prepare it first'):
            load_split(self.root, self.root / 'not_prepared')

    def test_audit_and_preparation_are_idempotent(self):
        with contextlib.redirect_stdout(io.StringIO()):
            frame, audit = audit_images(self.root, self.output)
            again = prepare_split(frame, audit, self.output)
        self.assertEqual(self.manifest, again)


if __name__ == '__main__':
    unittest.main()
