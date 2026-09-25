"""Regression checks for the consolidated result and progress tools."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import aggregate_results as reports
from tools import plot_curves
from tools.plot_curves import plot_single

METHODS = [entry for entry in reports.METHOD_ORDER if entry[0] == 'fedavg']


class ResultToolTests(unittest.TestCase):
    def test_best_cost_and_params_stay_separate_from_training_stop(self):
        path = self.directory / 'fedavg_biomedclip_unseen0_seed0_metrics.csv'
        path.write_text('round,is_best,A_G,A_P,A_U,O_bar,cumulative_communication_bytes,deployed_trainable_params,deployed_trainable_percentage,peak_memory_bytes\n'
                        '5,1,.4,.5,.6,.5,1024,1000000,1,2048\n'
                        '10,0,.3,.4,.5,.4,2048,500000,.5,3072\n')
        result = reports._parse_metrics_csv(path)
        self.assertEqual(result['best_cumulative_communication_bytes'], 1024)
        self.assertEqual(result['stop_cumulative_communication_bytes'], 2048)
        self.assertEqual(result['deployed_trainable_params'], 1000000)
        self.assertEqual(result['peak_memory_bytes'], 3072)
        results = reports.collect(str(self.directory), 0, METHODS)
        for rendered in (reports.build_markdown(results, 'Example', METHODS, 4),
                         reports.build_html(results, METHODS)):
            self.assertIn('Comm. through best', rendered)
            self.assertIn('Comm. through stop', rendered)
            self.assertIn('Best Round', rendered)
            self.assertIn('1.00 KiB', rendered)
            self.assertIn('2.00 KiB', rendered)
            self.assertIn('3.00 KiB', rendered)

    def test_json_unrounded_best_snapshot_takes_precedence_and_legacy_stop_is_not_best(self):
        base = self.directory / 'fedavg_biomedclip_unseen0_seed0'
        Path(str(base) + '_result.txt').write_text(
            'A_G: .1\nCumulative communication through stop: 1.00 KiB\n')
        old = reports._parse_result_txt(str(base) + '_result.txt')
        self.assertNotIn('best_cumulative_communication_bytes', old)
        value = dict(A_G=.432123, A_P=.5, A_U=.6, O_bar=.5, G_val=.6, P_val=.6,
                     X_val=.6, best_round=5, stopped_round=10)
        for scope, upload in [('best_efficiency', 100), ('efficiency', 200)]:
            value[scope] = {'overall': dict(cumulative_upload_bytes=upload, cumulative_download_bytes=upload,
                                            deployed_trainable_params=1000, reference_total_params=10000,
                                            peak_cuda_bytes=4096)}
        Path(str(base) + '_result.json').write_text(json.dumps(value))
        result = reports.collect(str(self.directory), 0, METHODS)[('fedavg', 'biomedclip')][0]
        self.assertEqual(result['A_G'], .432123)
        self.assertEqual(result['best_cumulative_communication_bytes'], 200)
        self.assertEqual(result['stop_cumulative_communication_bytes'], 400)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def test_progress_distinguishes_final_csv_only_and_pending_with_zero_scores(self):
        (self.directory / 'fedavg_biomedclip_unseen0_seed0_result.txt').write_text(
            'Best round: 30\nActual training rounds: 50\n'
            'A_G (Global): 0.0\nA_P (Personalized): 0.2\n'
            'A_U (Unseen): 0.4\nO_bar (Overall): 0.2\n')
        (self.directory / 'fedavg_biomedclip_unseen1_seed0_metrics.csv').write_text(
            'round,is_best,A_G,A_P,A_U,O_bar\n5,1,0.2,0.4,0.6,0.4\n10,0,,,,\n')
        text = reports.progress_table(str(self.directory), 0, METHODS, 6)
        self.assertIn('| FedAvg + Full-FT | 1/6 | 1 | 4 | 50 |', text)
        self.assertIn('0.1000', text)
        self.assertIn('not proof of a live process', text)
        results = reports.collect(str(self.directory), 0, METHODS)
        md = reports.build_markdown(results, 'Example', METHODS, expected_folds=6)
        self.assertIn('2/6', md)
        self.assertNotIn('2/2', md)

    def test_partial_final_file_does_not_count_as_complete(self):
        (self.directory / 'fedavg_biomedclip_unseen0_seed0_result.txt').write_text('A_G: 0.8\n')
        text = reports.progress_table(str(self.directory), 0, METHODS, 5)
        self.assertIn('| FedAvg + Full-FT | 0/5 | 0 | 5 |', text)

    def test_print_and_watch_preserve_read_only_usage(self):
        args = ['aggregate_results.py', '--save_dir', str(self.directory), '--folds', '5']
        for flag in ('--print', '--watch'):
            output = io.StringIO()
            with self.subTest(flag=flag), patch.object(sys, 'argv', args + [flag]), \
                    patch.object(reports.time, 'sleep', side_effect=KeyboardInterrupt), \
                    contextlib.redirect_stdout(output):
                reports.main()
            self.assertIn('0/5', output.getvalue())
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_default_reports_are_written_inside_selected_output_directory(self):
        with patch.object(sys, 'argv', [
                'aggregate_results.py', '--save_dir', str(self.directory), '--folds', '6']), \
                contextlib.redirect_stdout(io.StringIO()):
            reports.main()
        self.assertTrue((self.directory / 'results.md').exists())
        self.assertTrue((self.directory / 'results.html').exists())
        self.assertIn('0/6', (self.directory / 'results.md').read_text())

    def test_generic_loss_csv_is_plotted_without_overwriting_input(self):
        path = self.directory / 'old_loss.csv'
        original = 'round,train_loss_mean,val_loss_mean\n1,0.8,0.9\n2,0.5,0.6\n'
        path.write_text(original)
        with contextlib.redirect_stdout(io.StringIO()):
            plot_single(str(path))
            with patch.object(sys, 'argv', [
                    'plot_curves.py', '--all', '--save_dir', str(self.directory)]):
                plot_curves.main()
        self.assertEqual(path.read_text(), original)
        self.assertGreater((self.directory / 'old_loss_curves.png').stat().st_size, 0)


if __name__ == '__main__':
    unittest.main()
