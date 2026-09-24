"""Official GDR train preservation, fixed crossval halves and held-out isolation."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from datautil.prepare_data import (
    GDR_CLIENT_DATASETS, GDR_SPLIT_PROTOCOL, GDR_SPLIT_SEED,
    _load_gdr_partitions, fed_gdr, fed_gdr_w,
)
from tests import test_clip_metrics as fixtures
from util.clip_efficiency import CLIPEfficiencyTracker
from util.clip_recording import write_run_config
from util.evalandprint import _experiment_fingerprint


class GDRSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'FedGDR' / 'FundusDG_mini'
        self.split_dir = self.root / 'splits'
        self.split_dir.mkdir(parents=True)
        self.rows = {}
        for cid, name in enumerate(GDR_CLIENT_DATASETS):
            # Deliberately non-sorted train, imbalanced classes, odd/even pools.
            self.rows[name, 'train'] = [(f'{name}/train_{i}.png', i % 5)
                                        for i in reversed(range(40))]
            self.rows[name, 'crossval'] = [
                (f'{name}/grade_{grade}_{i}.png', grade)
                for grade, count in enumerate((7 + cid % 2, 4, 8, 4, 8))
                for i in range(count)]
            for split in ('train', 'crossval'):
                self.path(name, split).write_text(''.join(
                    f'{path} {label}\n' for path, label in self.rows[name, split]))
        self.original_files = {p: p.read_bytes() for p in self.split_dir.glob('*.txt')}

    def path(self, name, split):
        return self.split_dir / f'{name}_{split}.txt'

    def args(self, seed=0, unseen=-1):
        return SimpleNamespace(root_dir=self.tmp.name, batch=32, seed=seed,
                               unseen_client=unseen, dataset='fed_gdr')

    def expected(self, name, split):
        return [(str(self.root / path), label) for path, label in self.rows[name, split]]

    def test_train_unchanged_and_crossval_halves_exhaustive_disjoint_stratified(self):
        args = self.args()
        partitions = _load_gdr_partitions(args)
        self.assertEqual((args.n_clients, args.num_classes), (6, 5))
        self.assertEqual(args.dataset_split_protocol, GDR_SPLIT_PROTOCOL)
        self.assertEqual(args.dataset_split_seed, GDR_SPLIT_SEED)
        for name, (train, val, test) in zip(GDR_CLIENT_DATASETS, partitions):
            with self.subTest(source=name):
                self.assertEqual(list(zip(*train)), self.expected(name, 'train'))
                crossval = set(self.expected(name, 'crossval'))
                self.assertEqual(set(zip(*val)) | set(zip(*test)), crossval)
                self.assertEqual([len(val[0]), len(test[0])],
                                 [len(crossval) // 2, (len(crossval) + 1) // 2])
                self.assertFalse(set(train[0]) & (set(val[0]) | set(test[0])))
                self.assertFalse(set(val[0]) & set(test[0]))
                val_counts, test_counts = Counter(val[1]), Counter(test[1])
                self.assertEqual(set(val_counts), set(range(5)))
                self.assertEqual(set(test_counts), set(range(5)))
                self.assertTrue(all(abs(val_counts[k] - test_counts[k]) <= 1 for k in range(5)))
        self.assertEqual(self.original_files,
                         {p: p.read_bytes() for p in self.original_files})

    def test_all_seeds_and_folds_reuse_splits_and_target_gets_all_its_images(self):
        baseline_args = self.args()
        baseline = _load_gdr_partitions(baseline_args)
        for seed in (0, 29):
            for fold in range(6):
                with self.subTest(seed=seed, unseen=fold):
                    args = self.args(seed, fold)
                    groups = fed_gdr(args)
                    self.assertEqual(args.dataset_split_fingerprint,
                                     baseline_args.dataset_split_fingerprint)
                    self.assertTrue(all(group[fold] is None for group in groups))
                    held_out = args.unseen_data.dataset
                    name = GDR_CLIENT_DATASETS[fold]
                    self.assertEqual(set(zip(held_out.img_paths, held_out.labels)),
                                     set(self.expected(name, 'train') + self.expected(name, 'crossval')))
                    for cid in range(6):
                        if cid == fold:
                            continue
                        for group, expected in zip(groups, baseline[cid]):
                            dataset = group[cid].dataset
                            self.assertEqual((dataset.img_paths, dataset.labels), expected)
                            self.assertFalse(set(dataset.img_paths) & set(held_out.img_paths))
                    pooled = fed_gdr_w(args)
                    self.assertEqual(set(zip(pooled.img_paths, pooled.labels)),
                                     {row for cid, name in enumerate(GDR_CLIENT_DATASETS)
                                      if cid != fold for row in self.expected(name, 'train')})
                    self.assertFalse(set(pooled.img_paths) & set(held_out.img_paths))

    def test_crossval_order_and_root_trailing_slash_do_not_change_membership(self):
        args = self.args()
        expected = _load_gdr_partitions(args)
        for name in GDR_CLIENT_DATASETS:
            self.path(name, 'crossval').write_text(''.join(
                f'{path} {label}\n' for path, label in reversed(self.rows[name, 'crossval'])))
        repeated = self.args(seed=99)
        repeated.root_dir += '/'
        self.assertEqual(_load_gdr_partitions(repeated), expected)
        self.assertEqual(args.dataset_split_fingerprint, repeated.dataset_split_fingerprint)

    def test_split_does_not_reset_numpy_training_rng(self):
        state = np.random.get_state()
        _load_gdr_partitions(self.args())
        current = np.random.get_state()
        np.testing.assert_equal(state, current)

    def test_bad_source_lists_fail_instead_of_silently_repartitioning_train(self):
        train_path = self.path('APTOS', 'train')
        cv_path = self.path('APTOS', 'crossval')
        train_text = self.original_files[train_path].decode()
        cv_text = self.original_files[cv_path].decode()
        cases = [
            (train_path, train_text + train_text.splitlines()[0] + '\n', 'duplicate'),
            (cv_path, cv_text + cv_text.splitlines()[0] + '\n', 'duplicate'),
            (cv_path, cv_text + train_text.splitlines()[0] + '\n', 'overlap'),
            (train_path, train_text + 'APTOS/invalid.png 5\n', '0..4'),
            (cv_path, '', 'nonempty'),
            (cv_path, 'APTOS/one.png 0\nAPTOS/two.png 1\n', 'cannot stratify'),
        ]
        for path, text, message in cases:
            with self.subTest(error=message, source=path.name):
                path.write_text(text)
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        _load_gdr_partitions(self.args())
                finally:
                    path.write_bytes(self.original_files[path])

    def test_checkpoint_identity_changes_for_protocol_membership_and_labels(self):
        args = self.args()
        legacy = _experiment_fingerprint(args)
        _load_gdr_partitions(args)
        current = _experiment_fingerprint(args)
        self.assertNotEqual(legacy, current)
        path = self.path('APTOS', 'train')
        path.write_text(path.read_text().replace('train_39.png 4', 'train_39.png 3'))
        _load_gdr_partitions(args)
        changed_label = _experiment_fingerprint(args)
        self.assertNotEqual(current, changed_label)
        path.write_text(path.read_text().replace('train_39.png', 'replacement.png'))
        _load_gdr_partitions(args)
        self.assertNotEqual(changed_label, _experiment_fingerprint(args))

    def test_invalid_unseen_client_fails(self):
        for fold in (-2, 6):
            with self.assertRaisesRegex(ValueError, 'unseen_client'):
                _load_gdr_partitions(self.args(unseen=fold))

    def test_recorded_manifest_and_source_hashes_identify_actual_partition(self):
        args = fixtures.CLIPMetricTests.make_args(
            dataset='fed_gdr', root_dir=self.tmp.name, seed=0, batch=32,
            unseen_client=5, record_details=True)
        loaders = fed_gdr(args)
        algorithm = fixtures.FakeAlgorithm(args)
        algorithm.loss_fun = torch.nn.CrossEntropyLoss()
        tracker = CLIPEfficiencyTracker(algorithm, list(range(5)))
        output = Path(self.tmp.name) / 'run.pth'
        write_run_config(args, algorithm, loaders, str(output), tracker)
        config = json.loads(output.with_name('run_config.json').read_text())
        self.assertEqual(config['arguments']['dataset_split_protocol'], GDR_SPLIT_PROTOCOL)
        self.assertEqual(config['arguments']['dataset_split_fingerprint'],
                         args.dataset_split_fingerprint)
        self.assertEqual(len(config['dataset_files']), 12)
        for path, content in self.original_files.items():
            self.assertEqual(config['dataset_files'][str(path)]['sha256'],
                             hashlib.sha256(content).hexdigest())
        with output.with_name('run_split_manifest.csv').open() as stream:
            records = list(csv.DictReader(stream))
        for cid, name in enumerate(GDR_CLIENT_DATASETS):
            if cid == 5:
                expected = {'unseen': set(self.expected(name, 'train') + self.expected(name, 'crossval'))}
            else:
                expected = {split: set(zip(group[cid].dataset.img_paths, group[cid].dataset.labels))
                            for split, group in zip(('train', 'validation', 'test'), loaders)}
            actual = {}
            for row in records:
                if int(row['client']) == cid:
                    actual.setdefault(row['split'], set()).add((row['image_path'], int(row['label'])))
            self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
