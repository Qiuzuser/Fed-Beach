"""Lesion/content leakage prevention, official labels and fixed ISIC loaders."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
from PIL import Image

from datautil.clip.isic_split import (
    CLASSES, DEFAULT_DIRECTORY, GROUND_TRUTH, METADATA, PROTOCOL, SPLITS,
    assign_groups, clean_records, load_split, prepare_split, validate_assignments,
)
from datautil.clip.prepare_data import fed_isic2019
from util.clip.evaluation import _experiment_fingerprint


def records(centers=1, lesions=10, photos=2):
    rows = []
    for center in range(centers):
        for lesion in range(lesions):
            for photo in range(photos):
                index = len(rows)
                digest = hashlib.sha256(str(index).encode()).hexdigest()
                rows.append(dict(image_id=f'ISIC_{index:07d}', path=f'ISIC_{index:07d}.jpg',
                                 source_split='train', source_row=index, center=center,
                                 label=0, official_label=0, lesion_id=f'L{center}_{lesion}',
                                 encoded_sha256=digest, rgb_sha256=digest))
    return pd.DataFrame(rows)


class CleanupTests(unittest.TestCase):
    def test_transitive_lesions_and_duplicate_links_exclude_whole_cross_client_group(self):
        frame = records(centers=2, lesions=3)
        # L0_0 ==RGB== L0_1, while L0_1 also occurs in client 1.
        frame.loc[2, 'rgb_sha256'] = frame.loc[0, 'rgb_sha256']
        frame.loc[6:7, 'lesion_id'] = frame.loc[2, 'lesion_id']
        clean, inventory = clean_records(frame)
        self.assertEqual(set(inventory.loc[inventory.status == 'excluded', 'image_id']),
                         set(frame.loc[[0, 1, 2, 3, 6, 7], 'image_id']))
        self.assertEqual(len(clean), 6)
        self.assertEqual(inventory.loc[inventory.cross_client, 'group_id'].nunique(), 1)

    def test_content_conflict_excludes_distinct_associated_photos_too(self):
        frame = records(lesions=3)
        frame.loc[2, 'rgb_sha256'] = frame.loc[0, 'rgb_sha256']
        frame.loc[2:3, ['label', 'official_label']] = 1
        clean, inventory = clean_records(frame)
        self.assertEqual(set(clean.index), {4, 5})
        self.assertEqual(int(inventory.label_conflict.sum()), 4)
        self.assertTrue((inventory.iloc[:4].reason == 'unresolved_label_conflict').all())

    def test_official_annotation_mismatch_is_not_silently_relabelled(self):
        frame = records(lesions=3)
        frame.loc[0, 'official_label'] = 1
        clean, inventory = clean_records(frame)
        self.assertEqual(len(clean), 4)
        self.assertEqual(int(inventory.label_conflict.sum()), 2)
        self.assertEqual(inventory.loc[0, 'label'], 0)

    def test_dedup_is_stable_and_preserves_other_photos_of_linked_lesions(self):
        frame = records(lesions=3)
        frame.loc[2, 'rgb_sha256'] = frame.loc[0, 'rgb_sha256']
        clean, inventory = clean_records(frame.sample(frac=1, random_state=42))
        self.assertEqual(len(clean), 5)
        self.assertNotIn(frame.loc[2, 'image_id'], set(clean.image_id))
        self.assertIn(frame.loc[3, 'image_id'], set(clean.image_id))
        self.assertEqual(inventory.loc[2, 'representative_id'], frame.loc[0, 'image_id'])
        self.assertEqual(clean.loc[[0, 1, 3], 'group_id'].nunique(), 1)


class GroupAssignmentTests(unittest.TestCase):
    def test_multiphoto_groups_and_classes_are_balanced_in_every_split(self):
        # Two classes, each with ten 1-photo, ten 2-photo and ten 3-photo
        # lesions. Matching only image counts can concentrate the multi-view
        # lesions in train; this fixture admits a balanced exact 70/10/20 split.
        frame = records(lesions=60, photos=3)
        lesion_number = frame.source_row // 3
        frame['label'] = lesion_number // 30
        frame['official_label'] = frame.label
        group_size = (lesion_number % 30) // 10 + 1
        frame = frame[frame.source_row % 3 < group_size]
        clean, _ = clean_records(frame)
        with contextlib.redirect_stdout(io.StringIO()):
            result, details = assign_groups(clean)
            repeated, _ = assign_groups(clean.sample(frac=1, random_state=17))
        self.assertEqual(result.set_index('image_id').split.to_dict(),
                         repeated.set_index('image_id').split.to_dict())
        sizes = result.groupby(['label', 'group_id', 'split']).size().rename('photos').reset_index()
        for label in (0, 1):
            for split, expected in zip(SPLITS, (7, 1, 2)):
                current = sizes[(sizes.label == label) & (sizes.split == split)]
                self.assertEqual(current.photos.value_counts().to_dict(), {1: expected, 2: expected, 3: expected})
                self.assertEqual(float(current.photos.mean()), 2.)
        self.assertEqual(details['0']['total_absolute_image_deviation'], 0)
        self.assertEqual(details['0']['total_absolute_group_deviation'], 0)
        self.assertAlmostEqual(details['0']['balanced_distribution_objective'], 0.)

    def test_whole_lesions_hit_ratio_and_ignore_input_order(self):
        clean, _ = clean_records(records())
        with contextlib.redirect_stdout(io.StringIO()):
            first, _ = assign_groups(clean)
            second, _ = assign_groups(clean.sample(frac=1, random_state=12))
        self.assertEqual([int(first.split.eq(s).sum()) for s in SPLITS], [14, 2, 4])
        self.assertEqual(first.set_index('image_id').split.to_dict(),
                         second.set_index('image_id').split.to_dict())
        self.assertEqual(first.groupby('lesion_id').split.nunique().max(), 1)

    def test_rare_classes_are_not_split_or_duplicated_to_force_coverage(self):
        frame = records(lesions=13, photos=1)
        frame.loc[10:11, ['label', 'official_label']] = 1
        frame.loc[12, ['label', 'official_label']] = 2
        clean, _ = clean_records(frame)
        with contextlib.redirect_stdout(io.StringIO()):
            split, audit = assign_groups(clean)
        self.assertEqual(set(split.loc[split.label == 1, 'split']), {'train', 'test'})
        self.assertEqual(set(split.loc[split.label == 2, 'split']), {'train'})
        self.assertEqual(len(audit['0']['rare_classes']), 2)
        self.assertEqual(len(split), len(frame))

    def test_leakage_validation_rejects_changed_membership(self):
        clean, _ = clean_records(records())
        with contextlib.redirect_stdout(io.StringIO()):
            split, _ = assign_groups(clean)
        split.loc[0, 'split'] = next(s for s in SPLITS if s != split.loc[0, 'split'])
        with self.assertRaisesRegex(ValueError, 'leakage across splits'):
            validate_assignments(split)

    def test_checkpoint_identity_binds_protocol_and_membership(self):
        args = SimpleNamespace(dataset='fed_isic2019', dataset_split_protocol='isic2019_lesion_content_70_10_20_v1')
        old = _experiment_fingerprint(args)
        args.dataset_split_protocol = PROTOCOL
        args.dataset_split_fingerprint = 'assignment A'
        new = _experiment_fingerprint(args)
        self.assertNotEqual(old, new)
        args.dataset_split_fingerprint = 'assignment B'
        self.assertNotEqual(new, _experiment_fingerprint(args))

    def test_split_seed_changes_membership_without_changing_balance(self):
        clean, _ = clean_records(records(lesions=30))
        with contextlib.redirect_stdout(io.StringIO()):
            first, _ = assign_groups(clean, seed=0)
            second, _ = assign_groups(clean, seed=1)
        self.assertFalse(first.split.equals(second.split))
        self.assertEqual(first.groupby('split').size().to_dict(),
                         second.groupby('split').size().to_dict())


class PersistedSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name) / 'fed-isic2019'
        (cls.root / 'data').mkdir(parents=True)
        (cls.root / 'source_metadata').mkdir()
        frame = records(centers=6)
        pd.DataFrame({'image': frame.image_id, 'lesion_id': frame.lesion_id}).to_csv(cls.root / METADATA, index=False)
        truth = pd.DataFrame({'image': frame.image_id})
        for k, name in enumerate(CLASSES):
            truth[name] = frame.label.eq(k).astype(int)
        truth['UNK'] = 0
        truth.to_csv(cls.root / GROUND_TRUTH, index=False)
        images = []
        for i, row in frame.iterrows():
            buffer = io.BytesIO()
            Image.new('RGB', (8, 8), (i, 17, 59)).save(buffer, format='PNG')
            images.append(dict(image={'path': row.path, 'bytes': buffer.getvalue()},
                               label=int(row.label), center=int(row.center)))
        raw = pd.DataFrame(images)
        # Original source membership cuts through lesions deliberately.
        for split, subset in [('train', raw.iloc[::2]), ('test', raw.iloc[1::2])]:
            subset.to_parquet(cls.root / f'data/{split}-00000-of-00001.parquet', index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.frame, cls.manifest = prepare_split(cls.root)
        cls.output = cls.root / DEFAULT_DIRECTORY

    def test_saved_client_lists_and_original_labels(self):
        frame, manifest, _ = load_split(self.root)
        self.assertEqual(len(frame), 120)
        self.assertEqual(manifest['audit']['official_label_mismatches'], 0)
        for center in range(6):
            for split, count in zip(SPLITS, (14, 2, 4)):
                subset = pd.read_csv(self.output / f'client_{center}/{split}.csv')
                self.assertEqual(len(subset), count)

    def test_all_folds_and_seeds_use_same_membership_and_exclude_unseen_lesions(self):
        membership = {}
        for fold in range(6):
            args = SimpleNamespace(root_dir=self.tmp.name, batch=4, seed=fold * 17, unseen_client=fold)
            loaders = fed_isic2019(args)
            self.assertEqual(args.dataset_split_protocol, PROTOCOL)
            self.assertEqual(args.dataset_split_fingerprint, self.manifest['assignments_sha256'])
            self.assertTrue(all(group[fold] is None for group in loaders))
            unseen = args.unseen_data.dataset.df
            self.assertEqual(len(unseen), 20)
            for center in range(6):
                if center == fold:
                    continue
                for split, group in zip(SPLITS, loaders):
                    frame = group[center].dataset.df
                    self.assertFalse(set(frame.lesion_id) & set(unseen.lesion_id))
                    self.assertFalse(set(frame.rgb_sha256) & set(unseen.rgb_sha256))
                    key = center, split
                    self.assertEqual(membership.setdefault(key, frame.image_id.tolist()), frame.image_id.tolist())
            visible_train = pd.concat([loader.dataset.df for loader in loaders[0] if loader is not None])
            self.assertEqual(len(visible_train), 70)
            self.assertNotIn(fold, set(visible_train.center))
            self.assertEqual(set(visible_train.split), {'train'})
            image, label = args.unseen_data.dataset[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertEqual(label, 0)

    def test_manifest_and_source_tampering_are_rejected(self):
        for relative, message in [(DEFAULT_DIRECTORY + '/assignments.csv', 'split checksum mismatch'),
                                  (METADATA, 'source checksum mismatch')]:
            path = self.root / relative
            original = path.read_bytes()
            try:
                path.write_bytes(original + b'\n')
                with self.assertRaisesRegex(ValueError, message):
                    load_split(self.root)
            finally:
                path.write_bytes(original)

    def test_missing_manifest_does_not_fall_back_to_original_split(self):
        with self.assertRaisesRegex(FileNotFoundError, 'Prepare the audited ISIC split'):
            load_split(self.root, self.root / 'not_prepared')


if __name__ == '__main__':
    unittest.main()
