#!/usr/bin/env python3
"""Exercise the five launchers using a Python stub, without models or training."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.aggregate_results import parse_result_file
from tools.aggregate_results import METHOD_ORDER, EXTRA_METHOD_ORDER, collect, build_markdown, build_html

ROOT = Path(__file__).resolve().parents[1]
CLIP = {
    'run_isic_benchmark.sh': ('fed_isic2019', 6, '2e-2', '16.0', '2e-2', '3e-3', '4', '1e-5'),
    'run_gdr_benchmark.sh': ('fed_gdr', 6, '2e-2', '16.0', '2e-1', '3e-3', '4', '1e-5'),
    'run_camelyon17_benchmark.sh': ('fed_camelyon17', 5, '2e-2', '16.0', '2e-1', '3e-3', '16', '1e-4'),
    'run_covidxr_benchmark.sh': ('fed_covidxr', 5, '2e-2', '16.0', '1e-3', '1e-3', '4', '1e-4'),
}
PROTOCOL = {
    'iters': '200', 'wk_iters': '1', 'batch': '32', 'eval_every': '5',
    'patience': '8', 'min_train_rounds': '50', 'min_delta': '0.001',
}
MAIN_METHODS = {entry[0] for entry in METHOD_ORDER}
EXTRA_METHODS = {'fedotp', 'fedapt', 'clipadapter', 'facmic', 'lppp', 'bitfit',
                 'fedmedclip_fam_only', 'fedpego', 'fedavglora_r16', 'tripclip', 'clipast'}


def option(argv, name):
    return argv[argv.index('--' + name) + 1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.stub = self.base / 'python-stub'
        self.stub.write_text(
            f'#!{sys.executable}\n'
            'import json, os, sys\n'
            'args = sys.argv[1:]\n'
            'print(json.dumps({"args": args, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}))\n'
            'if "--alg" in args and args[args.index("--alg") + 1] == os.environ.get("FAIL_METHOD"):\n'
            '    raise SystemExit(7)\n')
        self.stub.chmod(0o700)
        self.run_index = 0

    def launch(self, script, *args, **env_overrides):
        self.run_index += 1
        save = self.base / f'output with spaces {self.run_index}'
        env = dict(
            os.environ, CLIP_PYTHON=str(self.stub), VLM_PYTHON=str(self.stub),
            CLIP_SAVE_DIR=str(save), VLM_SAVE_DIR=str(save),
            CLIP_DATA_ROOT='/unused data root', VLM_DATA_ROOT='/unused vlm root',
            CLIP_SEED='7', VLM_SEED='7', VLM_MODEL='/unused model',
            CUDA_VISIBLE_DEVICES='3', FAIL_METHOD='')
        env.update(env_overrides)
        result = subprocess.run(
            ['bash', str(ROOT / script), *args], cwd=self.base, env=env,
            capture_output=True, text=True, timeout=60)
        calls = []
        for log in sorted((save / 'logs').glob('*.log')):
            calls.extend(json.loads(line) for line in log.read_text().splitlines()
                         if line.startswith('{'))
        stdout_calls = [json.loads(line) for line in result.stdout.splitlines()
                        if line.startswith('{')]
        return result, calls, stdout_calls

    def assert_protocol(self, args, vlm=False):
        expected = dict(PROTOCOL)
        if vlm:
            expected.pop('wk_iters')
            expected.update(local_epochs='1', batch='16')
        for flag, value in expected.items():
            self.assertEqual(args.count('--' + flag), 1, args)
            self.assertEqual(option(args, flag), value)
        self.assertIn('--resume', args)
        self.assertEqual(option(args, 'seed'), '7')
        self.assertEqual(option(args, 'root_dir'),
                         '/unused vlm root/' if vlm else '/unused data root/')

    def test_exactly_five_experiment_shell_entries_and_help(self):
        expected = set(CLIP) | {'run_vlm_benchmark.sh'}
        scripts = [p for p in ROOT.rglob('*.sh')
                   if not {'.git', 'archive'}.intersection(p.relative_to(ROOT).parts)]
        actual = {p.name for p in scripts if p.name.startswith(
            ('run_', 'resume_', 'restart_', 'start_', 'job_vlm', 'submit_all_vlm'))
                  or p.name == 'run.sh'}
        self.assertEqual(actual, expected)
        self.assertFalse((ROOT / 'run_isic_parallel.py').exists())
        self.assertFalse((ROOT / 'main.py').exists())
        for script in expected:
            with self.subTest(script=script):
                subprocess.run(['bash', '-n', str(ROOT / script)], check=True)
                result, calls, stdout = self.launch(script, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('Usage:', result.stdout)
                self.assertFalse(calls or stdout)

    def test_main_methods_all_folds_protocol_and_gpu_assignment(self):
        for script, config in CLIP.items():
            with self.subTest(script=script):
                dataset, folds, *_ = config
                result, calls, stdout = self.launch(script, '0,2', 'all', 'all')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 14 * folds)
                pairs = set()
                for call in calls:
                    args = call['args']
                    self.assertIn('main_leave_one_out.py', args)
                    self.assertEqual(option(args, 'dataset'), dataset)
                    self.assert_protocol(args)
                    alg = option(args, 'alg')
                    if script == 'run_isic_benchmark.sh' and alg == 'fedavg':
                        self.assertEqual(option(args, 'checkpoint_every'), '10')
                    fold = int(option(args, 'unseen_client_id'))
                    pairs.add((alg, fold))
                    slot = (list(entry[0] for entry in METHOD_ORDER).index(alg) * folds + fold) % 2
                    self.assertEqual(call['gpu'], ('0', '2')[slot])
                self.assertEqual(pairs, {(m, f) for m in MAIN_METHODS for f in range(folds)})
                self.assertEqual(len(stdout), 1)
                self.assertIn('tools/aggregate_results.py', stdout[0]['args'])

    def test_extended_single_fold_preserves_method_settings(self):
        for script, config in CLIP.items():
            with self.subTest(script=script):
                _, _, lora_lr, alpha, ffa_lr, tpg_lr, tpg_ctx, tpg_wd = config
                result, calls, _ = self.launch(script, '1', 'extended', '2')
                self.assertEqual(result.returncode, 0, result.stderr)
                by_method = {option(c['args'], 'alg'): c['args'] for c in calls}
                self.assertEqual(set(by_method), MAIN_METHODS | EXTRA_METHODS)
                self.assertEqual(len(calls), 25)
                for args in by_method.values():
                    self.assert_protocol(args)
                    self.assertEqual(option(args, 'unseen_client_id'), '2')
                self.assertEqual(option(by_method['fedsalora'], 'lr'), lora_lr)
                self.assertEqual(option(by_method['fedsalora'], 'lora_alpha'), alpha)
                for flag, value in {'lora_r': '8', 'lora_dropout': '0.05',
                                    'weight_decay': '0', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['fedsalora'], flag), value)
                self.assertIn('--record_details', by_method['fedsalora'])
                for flag, value in {'lr': '2e-4', 'lora_r': '2', 'lora_alpha': '1.0',
                                    'lora_dropout': '0.25', 'weight_decay': '0.01',
                                    'lora_eta_min': '1e-6', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['fedavglora'], flag), value)
                self.assertIn('--record_details', by_method['fedavglora'])
                self.assertEqual(option(by_method['fedavglora_r16'], 'lora_r'), '16')
                for flag, value in {'model': 'biomedclip_pego', 'lr': '5e-4',
                                    'lora_r': '4', 'pego_groups': '4', 'pego_lambda': '1e-3',
                                    'lora_dropout': '0', 'weight_decay': '0',
                                    'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['fedpego'], flag), value)
                self.assertIn('--record_details', by_method['fedpego'])
                for flag, value in {'n_ctx': '16', 'lr': '1e-3', 'weight_decay': '5e-4',
                                    'prompt_warmup_lr': '1e-5', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['promptfl'], flag), value)
                self.assertIn('--record_details', by_method['promptfl'])
                for flag, value in {'model': 'biomedclip_trip', 'lr': '5e-4',
                                    'trip_experts': '4', 'n_ctx': '4', 'weight_decay': '0.01',
                                    'trip_gamma': '0.8', 'trip_anchor': '1.0',
                                    'trip_capacity_train': '1.0', 'trip_capacity_infer': '2.0',
                                    'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['tripclip'], flag), value)
                self.assertIn('--record_details', by_method['tripclip'])
                self.assertEqual(option(by_method['ffalora'], 'lr'), ffa_lr)
                self.assertEqual(option(by_method['ffalora'], 'lora_alpha'), '8.0')
                self.assertEqual(option(by_method['fedtpg'], 'lr'), tpg_lr)
                self.assertEqual(option(by_method['fedtpg'], 'n_ctx'), tpg_ctx)
                self.assertEqual(option(by_method['fedtpg'], 'weight_decay'), tpg_wd)
                self.assertEqual(option(by_method['fedclip'], 'lr'), '5e-5')
                for flag, value in {'model': 'biomedclip_adapter', 'lr': '1e-5',
                                    'adapter_ratio': '0.2', 'adapter_reduction': '4',
                                    'weight_decay': '5e-4', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['clipadapter'], flag), value)
                self.assertIn('--record_details', by_method['clipadapter'])
                for method in ('fedmedclip', 'fedmedclip_fam_only'):
                    for flag, value in {'model': 'biomedclip_fedmedclip', 'lr': '5e-4',
                                        'lr_mlp': '1e-4', 'weight_decay': '0.02',
                                        'fedmedclip_gamma': '0.97', 'checkpoint_every': '10'}.items():
                        self.assertEqual(option(by_method[method], flag), value)
                    self.assertIn('--record_details', by_method[method])
                self.assertEqual(option(by_method['fedselect'], 'la_epochs'), '1')
                self.assertEqual(option(by_method['fedselect'], 'lr'), '5e-2')
                self.assertEqual(option(by_method['fedselect'], 'weight_decay'), '0')
                self.assertEqual(option(by_method['fedselect'], 'checkpoint_every'), '10')
                self.assertIn('--record_details', by_method['fedselect'])
                for flag, value in {'model': 'biomedclip_ast', 'lr': '2e-5',
                                    'weight_decay': '0.01', 'ast_top_k': '6', 'ast_search_epochs': '1',
                                    'ast_image_weight': '1', 'ast_text_weight': '1',
                                    'ast_logit_weight': '1', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['clipast'], flag), value)
                self.assertIn('--record_details', by_method['clipast'])
                for flag, value in {'model': 'biomedclip_lastkblocks', 'lr': '1e-2',
                                    'sel_layers': '1', 'sel_balance': '10', 'sel_gap': '1',
                                    'sel_batch': '-1', 'weight_decay': '0', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['lastkblocks'], flag), value)
                self.assertIn('--record_details', by_method['lastkblocks'])
                self.assertEqual(option(by_method['surgicalft'], 'n_blocks'), '4')
                self.assertEqual(option(by_method['fedpgp'], 'fedpgp_temp'), '0.5')

    def test_single_method_and_inherited_gpu(self):
        result, calls, _ = self.launch('run_isic_benchmark.sh', '', 'fedapt', '5')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['gpu'], '3')
        self.assertEqual(option(calls[0]['args'], 'alg'), 'fedapt')
        self.assertEqual(option(calls[0]['args'], 'unseen_client_id'), '5')

    def test_trip_official_prompt_budget_override(self):
        result, calls, _ = self.launch('run_isic_benchmark.sh', '0', 'tripclip', '0',
                                      TRIP_EXPERTS='8', TRIP_N_CTX='32')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(option(calls[0]['args'], 'trip_experts'), '8')
        self.assertEqual(option(calls[0]['args'], 'n_ctx'), '32')

    def test_invalid_selection_does_not_launch(self):
        invalid = [('0', 'unknown', 'all'), ('0', 'fedavg', '6'),
                   ('0', 'fedavg', '-1'), ('0,0',), ('0,',), ('a b',),
                   ('0', 'all', 'all', 'extra')]
        for args in invalid:
            with self.subTest(args=args):
                result, calls, stdout = self.launch('run_isic_benchmark.sh', *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(calls or stdout)

    def test_failed_task_in_first_gpu_queue_is_reported(self):
        result, calls, stdout = self.launch(
            'run_covidxr_benchmark.sh', '0,1', 'all', '0', FAIL_METHOD='zeroshot')
        self.assertEqual(result.returncode, 1)
        self.assertIn('Some experiments failed', result.stderr)
        self.assertNotIn('Selected experiments completed', result.stdout)
        self.assertEqual(len(calls), 14)
        self.assertFalse(stdout, 'do not announce a successful aggregate after training fails')

    def test_vlm_all_single_method_and_failure(self):
        result, logs, calls = self.launch('run_vlm_benchmark.sh', '0,2', 'all')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(logs)
        self.assertEqual(len(calls), 12)
        for call in calls:
            self.assertEqual(call['gpu'], '0,2')
            self.assert_protocol(call['args'], vlm=True)
            self.assertEqual(option(call['args'], 'model_name'), '/unused model')
        result, _, calls = self.launch('run_vlm_benchmark.sh', '1', 'feddat_vlm')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(option(calls[0]['args'], 'dat_alpha'), '0.5')
        result, _, calls = self.launch(
            'run_vlm_benchmark.sh', '1', 'all', FAIL_METHOD='fedavg_vlm')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 2)
        result, logs, calls = self.launch('run_vlm_benchmark.sh', '1', 'unknown')
        self.assertEqual(result.returncode, 2)
        self.assertFalse(logs or calls)

    def test_collector_legacy_and_current_rows(self):
        for name, content, expected in (
            ('legacy', 'A_G (Global): 0.71 ± 0.01\nO (Overall): 0.74 ± 0.04\n',
             {'A_G': (0.71, 0.01), 'O': (0.74, 0.04)}),
            ('current', 'Full leave-one-out averages:\nA_G 0.81 ± 0.011\nO_bar 0.84 ± 0.041\n',
             {'A_G': (0.81, 0.011), 'O': (0.84, 0.041)}),
        ):
            path = self.base / (name + '.txt')
            path.write_text(content)
            self.assertEqual(parse_result_file(path), expected)

    def test_tables_include_supplementary_methods_and_correct_dataset_title(self):
        result = self.base / 'facmic_biomedclip_facmic_unseen2_seed7_result.txt'
        result.write_text('A_G: 0.71\nA_P: 0.72\nA_U: 0.73\nO_bar: 0.72\n')
        methods = METHOD_ORDER + EXTRA_METHOD_ORDER
        results = collect(str(self.base), 7, methods)
        self.assertEqual(results[('facmic', 'biomedclip_facmic')][2]['A_G'], 0.71)
        md = build_markdown(results, 'Fed-COVID-XR', methods)
        html = build_html(results, methods, 'Fed-COVID-XR')
        for table in (md, html):
            self.assertIn('FACMIC', table)
            self.assertIn('0.7100', table)
            self.assertIn('Fed-COVID-XR', table)
        self.assertNotIn('Fed-ISIC2019', html)


if __name__ == '__main__':
    unittest.main()
