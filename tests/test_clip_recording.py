"""CPU checks for complete experiment records and validation-only selection."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from datautil.clip.prepare_data import FedISIC2019Dataset, ISIC_LABEL_NAMES
from tests import test_clip_metrics as fixtures
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.recording import write_run_config, record_training, refresh_curves
from util.clip.evaluation import evalandprint, _experiment_fingerprint


class CLIPRecordingTests(unittest.TestCase):
    def test_isic_class_names_and_fingerprint_follow_official_label_order(self):
        self.assertEqual(ISIC_LABEL_NAMES[:2], ['Melanoma', 'Melanocytic nevi'])
        args = fixtures.CLIPMetricTests.make_args(
            dataset='fed_isic2019', label_names=list(ISIC_LABEL_NAMES))
        current = _experiment_fingerprint(args)
        args.label_names[:2] = reversed(args.label_names[:2])
        self.assertNotEqual(current, _experiment_fingerprint(args))

    def test_actual_optimizer_and_sample_membership_are_recorded(self):
        args = fixtures.CLIPMetricTests.make_args(record_details=True, root_dir='/unused/')
        algorithm = fixtures.FakeAlgorithm(args)
        algorithm.loss_fun = torch.nn.CrossEntropyLoss()
        algorithm.optimizers = [torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.05)
                                for model in algorithm.client_model]
        def loader(name):
            frame = pd.DataFrame([{'image': {'path': name}, 'label': 0}])
            return torch.utils.data.DataLoader(FedISIC2019Dataset(frame), batch_size=1)
        loaders = [[loader(f'{split}_{cid}.jpg') if cid < 2 else None for cid in range(3)]
                   for split in ('train', 'val', 'test')]
        args.unseen_data = loader('unseen_2.jpg')
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            checkpoint = str(Path(tmp) / 'run.pth')
            write_run_config(args, algorithm, loaders, checkpoint, tracker)
            config = json.loads((Path(tmp) / 'run_config.json').read_text())
            self.assertEqual(config['optimizer_configs_by_client'][0]['groups'][0]['weight_decay'], .05)
            self.assertEqual(config['dataset_counts']['2'], {'unseen': 1})
            with (Path(tmp) / 'run_split_manifest.csv').open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 7)
            self.assertTrue((Path(tmp) / 'run_source.zip').exists())
            record_training(checkpoint, 1, 0, 1, .75, .01, 1)
            refresh_curves(checkpoint)
            self.assertTrue((Path(tmp) / 'run_training_loss.png').exists())

    def test_nonbest_test_scores_are_recorded_without_reselecting_checkpoint(self):
        args = fixtures.CLIPMetricTests.make_args(record_details=True)
        server = {'v0': .8, 'v1': .8, 't0': .4, 't1': .4, 'unseen': .4}
        client = {(cid, name): (.4 if name.startswith('t') else .8)
                  for cid in (0, 1) for name in (f'tr{cid}', f'v{cid}', f't{cid}')}
        algorithm = fixtures.FakeAlgorithm(args, server, client)
        best_metrics = {}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch('util.clip.recording.refresh_curves'):
            checkpoint = str(Path(tmp) / 'run.pth')
            result = evalandprint(args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                                  ['t0', 't1', None], checkpoint, [0.] * 3, [0.] * 3,
                                  0, False, best_val_metrics=best_metrics)
            algorithm.server_scores.update({'v0': .7, 'v1': .7, 't0': .99, 't1': .99, 'unseen': .99})
            algorithm.client_scores.update({(cid, f'v{cid}'): .7 for cid in (0, 1)})
            algorithm.client_scores.update({(cid, f't{cid}'): .99 for cid in (0, 1)})
            evalandprint(args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                         ['t0', 't1', None], checkpoint, result[0], result[1],
                         1, False, result[3], result[4], best_val_metrics=best_metrics)
            saved = torch.load(checkpoint, weights_only=False)
            self.assertEqual(saved['best_round'], 1)
            self.assertAlmostEqual(saved['A_G'], .4)
            self.assertEqual(result[1][:2], [.4, .4])
            records = [json.loads(line) for line in (Path(tmp) / 'run_evaluations.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertFalse(records[1]['is_best'])
            self.assertAlmostEqual(records[1]['G'], .99)
            self.assertAlmostEqual(records[1]['O'], .99)
            self.assertAlmostEqual(records[1]['test']['0']['P_bacc'], .99)


if __name__ == '__main__':
    unittest.main()
