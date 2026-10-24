"""Regression checks for the consolidated result and progress tools."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.clip import aggregate_results as reports
from tools.clip import plot_curves
from tools.clip.plot_curves import plot_single

METHODS = [entry for entry in reports.METHOD_ORDER if entry[0] == 'fedavg']


class ResultToolTests(unittest.TestCase):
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
