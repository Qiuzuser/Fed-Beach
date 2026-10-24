"""Verify the suite associates reported capabilities with validation-selected cost."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from util.vlm.legacy_reporting import summarize_method, refresh


class VLMSuiteSummaryTests(unittest.TestCase):
    def test_selection_uses_validation_and_communication_at_that_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'fedavglora_vlm'
            directory.mkdir()
            job = {'algorithm': 'fedavglora_vlm', 'group': 'LoRA', 'role': 'Global',
                   'method': 'FedAvg + LoRA', 'status': 'running'}
            rows = [
                dict(round=5, X_val=.2, is_best=1, A_G=.9, A_P=.9, A_U=.9,
                     O_bar=.9, communication_bytes=100),
                dict(round=10, X_val=.3, is_best=1, A_G=.3, A_P=.6, A_U=.3,
                     O_bar=.4, communication_bytes=200),
                dict(round=15, X_val=.3, is_best=0, A_G='', A_P='', A_U='',
                     O_bar='', communication_bytes=300),
            ]
            with (directory / 'run_metrics.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            (directory / 'run_progress.json').write_text(json.dumps({
                'round': 16, 'efficiency': {'trainable_params': 68400000,
                    'trainable_percentage': .96, 'communication_bytes': 320,
                    'peak_memory_bytes': 2048}}))
            result = summarize_method(directory, job)
            self.assertEqual(result['best_round'], 10)
            self.assertAlmostEqual(result['O'], .4)
            self.assertEqual(result['communication_to_best_bytes'], 200)
            self.assertEqual(result['communication_total_bytes'], 320)
            self.assertEqual(result['Params'], '68.40M(0.96%)')
            self.assertEqual(result['completed_training_rounds'], 16)
            refresh(root, {'jobs': [job]})
            with (root / 'results.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['G (%)'], '30.00')
            self.assertEqual(row['O (%)'], '40.00')
            self.assertEqual(row['Comm.'], '200.00 B')
            self.assertEqual(row['Comm. actual'], '320.00 B')

    def test_pending_method_has_no_invented_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            job = {'algorithm': 'trip_vlm', 'group': 'Prompt', 'role': 'U',
                   'method': 'TRIP-LLaVA', 'status': 'pending'}
            result = summarize_method(directory, job)
            for key in ('best_round', 'G', 'P', 'U', 'O', 'communication_to_best_bytes'):
                self.assertIsNone(result[key])


if __name__ == '__main__':
    unittest.main()
