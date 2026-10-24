import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.clip.aggregate_results import collect
from tools.clip.run_clip_suite import AdoptedProcess, matching_completed, migrate_flat_fedavg, resolved_arguments, stem
from util.clip.evaluation import _experiment_metadata


class ISICSuiteTests(unittest.TestCase):
    def test_supervisor_adopts_only_the_recorded_command_without_restarting_it(self):
        command = [sys.executable, '-c', 'import sys; print("ready", flush=True); sys.stdin.read()']
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), 'ready')
            task = {'pid': process.pid, 'command': command}
            adopted = AdoptedProcess(task)
            self.assertIsNone(adopted.poll())
            with self.assertRaisesRegex(ValueError, 'Cannot verify'):
                AdoptedProcess({'pid': process.pid, 'command': command + ['different-run']})
            process.communicate(timeout=5)
            with patch('tools.clip.run_clip_suite.matching_completed', return_value=True):
                self.assertEqual(adopted.poll(), 0)
            self.assertFalse(task['exit_code_observed'])
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()

    @patch('datautil.clip.isic_split.load_split', return_value=(None, {
        'protocol': 'isic2019_lesion_content_70_10_20_v2',
        'assignments_sha256': 'fixed-audited-membership'}, None))
    def test_completed_fold_requires_matching_recipe_and_both_weights(self, _split):
        with tempfile.TemporaryDirectory() as tmp:
            task = {'command': ['python', '-u', 'main_leave_one_out.py', '--alg', 'fedavg',
                                 '--save_path', tmp, '--unseen_client_id', '0', '--record_details']}
            args = resolved_arguments(task)
            args.dataset_split_protocol = 'isic2019_lesion_content_70_10_20_v2'
            args.dataset_split_fingerprint = 'fixed-audited-membership'
            base = stem(task)
            result = {key: .5 for key in ('A_G', 'A_P', 'A_U', 'O_bar', 'best_round', 'stopped_round')}
            Path(str(base) + '_result.json').write_text(json.dumps(result))
            Path(str(base) + '_config.json').write_text(json.dumps({
                'arguments': vars(args), 'experiment_metadata': _experiment_metadata(args)}))
            for suffix in ('.pth', '_last.pth', '_result.txt'):
                Path(str(base) + suffix).write_text('fixture')
            self.assertTrue(matching_completed(task))
            config_path = Path(str(base) + '_config.json')
            current_config = config_path.read_text()
            stale = json.loads(current_config)
            stale['arguments']['dataset_split_protocol'] = 'isic2019_lesion_content_70_10_20_v1'
            stale['experiment_metadata'] = _experiment_metadata(
                type(args)(**stale['arguments']))
            config_path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, 'different configuration'):
                matching_completed(task)
            config_path.write_text(current_config)
            task['command'] += ['--lr', '.987']
            with self.assertRaisesRegex(ValueError, 'different configuration'):
                matching_completed(task)
            task['command'] = task['command'][:-2]
            Path(str(base) + '_last.pth').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                matching_completed(task)

    def test_method_folder_takes_precedence_over_flat_historical_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'fedavg_biomedclip_unseen0_seed0_result.txt'
            old = 'A_G: 0.1\nA_P: 0.1\nA_U: 0.1\nO_bar: 0.1\n'
            new = old.replace('0.1', '0.9')
            (root / name).write_text(old)
            (root / 'fedavg').mkdir()
            # Do not silently fall back to a stale result while a new run is pending.
            self.assertEqual(collect(tmp, 0)[('fedavg', 'biomedclip')], {})
            (root / 'fedavg' / name).write_text(new)
            self.assertEqual(collect(tmp, 0)[('fedavg', 'biomedclip')][0]['A_G'], .9)

    def test_relocation_preserves_weight_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            filename = 'fedavg_biomedclip_unseen0_seed0.pth'
            data = b'weight fixture\x00\x01'
            (root / filename).write_bytes(data)
            migrate_flat_fedavg(root)
            self.assertEqual((root / 'fedavg' / filename).read_bytes(), data)
            self.assertFalse((root / filename).exists())
            (root / filename).write_bytes(b'new')
            with self.assertRaises(FileExistsError):
                migrate_flat_fedavg(root)
            self.assertEqual((root / filename).read_bytes(), b'new')
            self.assertEqual((root / 'fedavg' / filename).read_bytes(), data)


if __name__ == '__main__':
    unittest.main()
