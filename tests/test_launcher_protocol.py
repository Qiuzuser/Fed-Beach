#!/usr/bin/env python3
"""Exercise current launchers using a Python stub, without models or training."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools.clip.aggregate_results import parse_result_file
from tools.clip.aggregate_results import METHOD_ORDER, collect, build_markdown, build_html

ROOT = Path(__file__).resolve().parents[1]
CLIP = {'tools/clip/run_isic_legacy_benchmark.sh': ('fed_isic2019', 6, '2e-2', '16.0')}

PROTOCOL = {
    'iters': '200', 'wk_iters': '1', 'batch': '32', 'eval_every': '5',
    'patience': '8', 'min_train_rounds': '50', 'min_delta': '0.001',
}
MAIN_METHODS = {entry[0] for entry in METHOD_ORDER}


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
            SAM_PYTHON=str(self.stub),
            CLIP_SAVE_DIR=str(save), VLM_SAVE_DIR=str(save), SAM_SAVE_DIR=str(save),
            CLIP_DATA_ROOT='/unused data root', VLM_DATA_ROOT='/unused vlm root',
            SAM_DATA_ROOT='/unused sam root', SAM_CHECKPOINT='/unused sam.pth',
            CLIP_SEED='7', VLM_SEED='7', SAM_SEED='7', VLM_MODEL='/unused model',
            CUDA_VISIBLE_DEVICES='3', FAIL_METHOD='')
        env.update(env_overrides)
        result = subprocess.run(
            ['bash', str(ROOT / script), *args], cwd=self.base, env=env,
            capture_output=True, text=True, timeout=60)
        calls = []
        for log in sorted(save.rglob('*.log')):
            calls.extend(json.loads(line) for line in log.read_text().splitlines()
                         if line.startswith('{'))
        stdout_calls = [json.loads(line) for line in result.stdout.splitlines()
                        if line.startswith('{')]
        return result, calls, stdout_calls

    def assert_protocol(self, args, vlm=False):
        expected = dict(PROTOCOL)
        if vlm:
            expected.pop('wk_iters')
            expected.update(local_epochs='1', batch='16', checkpoint_every='10')
        for flag, value in expected.items():
            self.assertEqual(args.count('--' + flag), 1, args)
            self.assertEqual(option(args, flag), value)
        self.assertIn('--resume', args)
        self.assertEqual(option(args, 'seed'), '7')
        self.assertEqual(option(args, 'root_dir'),
                         '/unused vlm root/' if vlm else '/unused data root/')

    def test_current_experiment_shell_entries_and_help(self):
        expected = {
            'run_sam_benchmark.sh', 'run_medsam_benchmark.sh',
            'run_biomedclip_benchmark.sh', 'run_openai_clip_benchmark.sh',
            'run_llava_med_benchmark.sh', 'run_llava_next_benchmark.sh',
        }
        # Immutable result snapshots and archived launchers are not current entry points.
        scripts = list(ROOT.glob('*.sh'))
        actual = {p.name for p in scripts if p.name.startswith(
            ('run_', 'resume_', 'restart_', 'start_', 'job_vlm', 'submit_all_vlm'))
                  or p.name == 'run.sh'}
        self.assertEqual(actual, expected)
        self.assertFalse((ROOT / 'run_isic_parallel.py').exists())
        self.assertFalse((ROOT / 'main.py').exists())
        for script in expected | set(CLIP):
            with self.subTest(script=script):
                subprocess.run(['bash', '-n', str(ROOT / script)], check=True)
                result, calls, stdout = self.launch(script, '--help')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('Usage:', result.stdout)
                self.assertFalse(calls or stdout)

    def test_sam_and_medsam_current_protocol_and_gpu_assignment(self):
        methods = ('fedavg_sam', 'fedavglora_sam', 'fedsalora_sam', 'fedpego_sam',
                   'fedvpt_sam', 'fedpgp_sam', 'trip_sam', 'fedavgadapter_sam',
                   'ditto_sam', 'feddgga_sam', 'fedavglateft_sam', 'fedspu_sam', 'fedavggps_sam')
        by_backbone = {}
        for backbone in ('sam', 'medsam'):
            with self.subTest(backbone=backbone):
                script = f'run_{backbone}_benchmark.sh'
                result, calls, stdout = self.launch(
                    script, '0,2', 'all', 'all', SAM_RECIPE='unified',
                    SAM_BACKBONES='both', SAM_PLAN_ONLY='0', SAM_FLAT_OUTPUT='0',
                    SAM_SELECTION_POLICY='objective', MEDSAM_CHECKPOINT='/unused medsam.pth')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 91)
                self.assertEqual(len(stdout), 2, 'one CPU preflight and one result summary')
                self.assertIn('--validate_only', stdout[0]['args'])
                self.assertEqual(option(stdout[0]['args'], 'backbone'), backbone)
                self.assertIn('tools/sam/summarize_sam.py', stdout[1]['args'])
                self.assertEqual(Path(option(stdout[1]['args'], 'save_dir')).name, backbone)
                pairs = set()
                by_backbone[backbone] = {}
                for call in calls:
                    args = call['args']
                    alg = option(args, 'alg')
                    fold = int(option(args, 'unseen_client_id'))
                    pairs.add((alg, fold))
                    expected = dict(recipe='unified', selection_policy='objective', dataset='nuclei',
                                    backbone=backbone, batch='4', iters='200', eval_every='1', patience='40',
                                    min_train_rounds='50', min_delta='0.001', checkpoint_every='10',
                                    lr='1e-4', weight_decay='0.01' if alg == 'fedavg_sam' else '0',
                                    sam_checkpoint=f'/unused {backbone}.pth')
                    for flag, value in expected.items():
                        self.assertEqual(args.count('--' + flag), 1, args)
                        self.assertEqual(option(args, flag), value)
                    self.assertIn('--resume', args)
                    self.assertEqual(Path(option(args, 'save_path')).parts[-2:], (backbone, alg))
                    self.assertEqual(call['gpu'], ('0', '2')[(methods.index(alg) * 7 + fold) % 2])
                    normalized = list(args)
                    for flag in ('backbone', 'sam_checkpoint', 'save_path'):
                        normalized[normalized.index('--' + flag) + 1] = '<backbone-specific>'
                    by_backbone[backbone][alg, fold] = normalized
                self.assertEqual(pairs, {(alg, fold) for alg in methods for fold in range(7)})
        self.assertEqual(by_backbone['sam'], by_backbone['medsam'])

    def test_sam_entries_reject_bad_selection_and_report_training_failure(self):
        for script in ('run_sam_benchmark.sh', 'run_medsam_benchmark.sh'):
            for args in [('0', 'perada_sam', 'all'), ('0', 'ditto_sam', '7'), ('0,0', 'all', '0')]:
                result, calls, stdout = self.launch(script, *args, SAM_PLAN_ONLY='0', SAM_RECIPE='unified')
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(calls or stdout)
            result, calls, stdout = self.launch(script, '0', 'adapter', 'all',
                                               SAM_RECIPE='legacy', SAM_PLAN_ONLY='0')
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse(calls or stdout, 'invalid groups must fail before even the first task')
            result, calls, stdout = self.launch(script, '0,2', 'adapter', '0',
                                               SAM_RECIPE='unified', SAM_PLAN_ONLY='0',
                                               FAIL_METHOD='ditto_sam')
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(stdout), 1, 'only the preflight; do not summarize a failed queue')
            self.assertIn('Some experiments failed', result.stderr)

    def test_sam_legacy_launcher_protocol_and_gpu_assignment(self):
        result, calls, stdout = self.launch('run_sam_benchmark.sh', '0,2', 'all', 'all',
                                           SAM_DATASET='nuclei', SAM_RECIPE='legacy', SAM_BACKBONES='sam')
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {'iters': '200', 'batch': '4', 'eval_every': '1', 'patience': '40',
                    'min_train_rounds': '50', 'min_delta': '0.001', 'checkpoint_every': '10',
                    'seed': '7', 'data_root': '/unused sam root', 'sam_checkpoint': '/unused sam.pth'}
        method_flags = {
            'fedavg_sam': {'lr': '1e-4', 'weight_decay': '0.01'},
            'fedavglora_sam': {'lr': '5e-4', 'weight_decay': '0.1', 'lora_r': '16', 'lora_alpha': '16',
                               'lora_dropout': '0', 'warmup_ratio': '0.06', 'max_grad_norm': '1.0'},
            'fedsalora_sam': {'lr': '0.02', 'weight_decay': '0', 'lora_r': '16', 'lora_alpha': '16',
                              'lora_dropout': '0.05'},
            'fedpego_sam': {'lr': '5e-4', 'weight_decay': '0', 'lora_r': '4', 'pego_groups': '4',
                            'pego_lambda': '1e-3'},
            'fedvpt_sam': {'lr': '0.01', 'weight_decay': '1e-4', 'prompt_tokens': '8',
                           'decoder_prompt_tokens': '8', 'prompt_dropout': '0.1', 'warmup_rounds': '10'},
            'fedpgp_sam': {'lr': '1e-3', 'weight_decay': '5e-4', 'prompt_tokens': '8',
                           'decoder_prompt_tokens': '8', 'pgp_rank': '4', 'pgp_mu': '1', 'pgp_temp': '0.5'},
            'trip_sam': {'lr': '5e-4', 'weight_decay': '0.01', 'prompt_tokens': '8', 'decoder_prompt_tokens': '8',
                         'trip_experts': '4', 'trip_alpha': '1', 'trip_gamma': '0.8', 'trip_capacity_train': '1',
                         'trip_capacity_infer': '2'},
            'fedavgadapter_sam': {'lr': '1e-4', 'weight_decay': '0', 'adapter_mlp_ratio': '0.25',
                                  'adapter_scale': '0.5', 'adapter_pos_weight': '2'},
            'feddgga_sam': {'lr': '1e-3', 'weight_decay': '5e-4', 'adapter_mlp_ratio': '0.25',
                            'adapter_scale': '0.5', 'ga_momentum': '0.9', 'ga_step_size': '0.2',
                            'ga_lr_decay_at': '0.8', 'ga_lr_gamma': '0.1'},
            'fedavglateft_sam': {'lr': '1e-4', 'weight_decay': '0', 'lateft_last_k': '6',
                                'lateft_pos_weight': '2'},
        }
        self.assertEqual(len(calls), 7 * len(method_flags))
        pairs = set()
        for call in calls:
            args = call['args']
            self.assertIn('main_sam.py', args)
            alg = option(args, 'alg')
            for flag, value in {**expected, **method_flags[alg]}.items():
                self.assertEqual(args.count('--' + flag), 1, args)
                self.assertEqual(option(args, flag), value)
            if alg == 'fedavg_sam':
                self.assertNotIn('--lora_r', args)
            self.assertIn('--resume', args)
            self.assertEqual(Path(option(args, 'save_path')).name, alg)
            fold = int(option(args, 'unseen_client_id'))
            self.assertEqual(call['gpu'], ('0', '2')[(list(method_flags).index(alg) * 7 + fold) % 2])
            pairs.add((alg, fold))
        self.assertEqual(pairs, {(alg, fold) for alg in method_flags for fold in range(7)})
        self.assertEqual(len(stdout), 2)
        self.assertIn('tools/sam/summarize_sam.py', stdout[-1]['args'])

    def test_fedsav2_named_rerun_has_its_own_directory_recipe_and_head_policy(self):
        result, calls, stdout = self.launch('run_sam_benchmark.sh', '0,1,2,3', 'FedSAv2', 'all')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 7)
        for call in calls:
            args = call['args']
            expected = {'alg': 'FedSAv2', 'batch': '4', 'lr': '5e-4', 'weight_decay': '0.1',
                        'lora_r': '16', 'lora_alpha': '16', 'lora_dropout': '0',
                        'warmup_ratio': '0.06', 'max_grad_norm': '1.0', 'eval_every': '1',
                        'patience': '40', 'min_train_rounds': '50', 'fedsa_global_head': 'val_select'}
            for flag, value in expected.items():
                self.assertEqual(option(args, flag), value)
            self.assertEqual(Path(option(args, 'save_path')).name, 'FedSAv2')
            self.assertEqual(call['gpu'], str(int(option(args, 'unseen_client_id')) % 4))

    def test_main_methods_all_folds_protocol_and_gpu_assignment(self):
        for script, config in CLIP.items():
            with self.subTest(script=script):
                dataset, folds, *_ = config
                result, calls, stdout = self.launch(script, '0,2', 'all', 'all')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 13 * folds)
                pairs = set()
                for call in calls:
                    args = call['args']
                    self.assertIn('main_leave_one_out.py', args)
                    self.assertEqual(option(args, 'dataset'), dataset)
                    if script in ('tools/clip/run_isic_legacy_benchmark.sh', 'run_camelyon17_benchmark.sh'):
                        self.assertEqual(Path(option(args, 'save_path')).name, option(args, 'alg'))
                        self.assertIn('--record_details', args)
                        self.assertEqual(option(args, 'checkpoint_every'), '10')
                    self.assert_protocol(args)
                    alg = option(args, 'alg')
                    if script == 'tools/clip/run_isic_legacy_benchmark.sh' and alg == 'fedavg':
                        self.assertEqual(option(args, 'checkpoint_every'), '10')
                    fold = int(option(args, 'unseen_client_id'))
                    pairs.add((alg, fold))
                    slot = (list(entry[0] for entry in METHOD_ORDER).index(alg) * folds + fold) % 2
                    self.assertEqual(call['gpu'], ('0', '2')[slot])
                self.assertEqual(pairs, {(m, f) for m in MAIN_METHODS for f in range(folds)})
                self.assertEqual(len(stdout), 1)
                self.assertIn('tools/clip/aggregate_results.py', stdout[0]['args'])

    def test_current_single_fold_preserves_method_settings(self):
        for script, config in CLIP.items():
            with self.subTest(script=script):
                _, _, lora_lr, alpha = config
                result, calls, _ = self.launch(script, '1', 'all', '2')
                self.assertEqual(result.returncode, 0, result.stderr)
                by_method = {option(c['args'], 'alg'): c['args'] for c in calls}
                self.assertEqual(set(by_method), MAIN_METHODS)
                self.assertEqual(len(calls), 13)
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
                self.assertEqual(option(by_method['fedclip'], 'lr'), '5e-5')
                for flag, value in {'model': 'biomedclip_fedclip', 'lr': '5e-5',
                                    'ga_step_size': '0.2', 'weight_decay': '0.2', 'checkpoint_every': '10'}.items():
                    self.assertEqual(option(by_method['fedclipga'], flag), value)
                self.assertIn('--record_details', by_method['fedclipga'])
                for method in ('fedmedclip',):
                    for flag, value in {'model': 'biomedclip_fedmedclip', 'lr': '5e-4',
                                        'lr_mlp': '1e-4', 'weight_decay': '0.02',
                                        'fedmedclip_gamma': '0.97', 'checkpoint_every': '10'}.items():
                        self.assertEqual(option(by_method[method], flag), value)
                    self.assertIn('--record_details', by_method[method])
                self.assertEqual(option(by_method['fedspu'], 'spu_neuron_fraction'), '0.5')
                self.assertEqual(option(by_method['fedspu'], 'lr'), '2e-5')
                self.assertEqual(option(by_method['fedspu'], 'weight_decay'), '0.01')
                self.assertEqual(option(by_method['fedspu'], 'checkpoint_every'), '10')
                self.assertIn('--record_details', by_method['fedspu'])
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
                self.assertEqual(option(by_method['fedpgp'], 'fedpgp_temp'), '0.5')

    def test_single_method_and_inherited_gpu(self):
        result, calls, _ = self.launch('tools/clip/run_isic_legacy_benchmark.sh', '', 'clipast', '5')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['gpu'], '3')
        self.assertEqual(option(calls[0]['args'], 'alg'), 'clipast')
        self.assertEqual(option(calls[0]['args'], 'unseen_client_id'), '5')

    def test_trip_official_prompt_budget_override(self):
        result, calls, _ = self.launch('tools/clip/run_isic_legacy_benchmark.sh', '0', 'tripclip', '0',
                                      TRIP_EXPERTS='8', TRIP_N_CTX='32')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(option(calls[0]['args'], 'trip_experts'), '8')
        self.assertEqual(option(calls[0]['args'], 'n_ctx'), '32')

    def test_invalid_selection_does_not_launch(self):
        invalid = [('0', 'unknown', 'all'), ('0', 'extended', 'all'),
                   ('0', 'zeroshot', 'all'), ('0', 'fedotp', '0'),
                   ('0', 'fedmedclip_full', '0'), ('0', 'fedavglora_r16', '0'),
                   ('0', 'fedavg', '6'),
                   ('0', 'fedavg', '-1'), ('0,0',), ('0,',), ('a b',),
                   ('0', 'all', 'all', 'extra')]
        for args in invalid:
            with self.subTest(args=args):
                result, calls, stdout = self.launch('tools/clip/run_isic_legacy_benchmark.sh', *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(calls or stdout)

    def test_failed_task_in_first_gpu_queue_is_reported(self):
        result, calls, stdout = self.launch(
            'tools/clip/run_isic_legacy_benchmark.sh', '0,1', 'all', '0', FAIL_METHOD='fedavg')
        self.assertEqual(result.returncode, 1)
        self.assertIn('Some experiments failed', result.stderr)
        self.assertNotIn('Selected experiments completed', result.stdout)
        self.assertEqual(len(calls), 13)
        self.assertFalse(stdout, 'do not announce a successful aggregate after training fails')

    def test_two_vlm_entries_fix_the_backbone_and_forward_arguments(self):
        for backbone in ('llava_med','llava_next'):
            result,logs,calls=self.launch(f'run_{backbone}_benchmark.sh','2','selective','1','--plan_only')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertFalse(logs)
            self.assertEqual(len(calls),1)
            args=calls[0]['args']
            self.assertTrue(args[0].endswith('tools/vlm/run_vlm_benchmark.py'))
            self.assertEqual(args[1:5],[backbone,'2','selective','1'])
            self.assertIn('--plan_only',args)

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

    def test_tables_include_current_methods_and_correct_dataset_title(self):
        result = self.base / 'clipast_biomedclip_ast_unseen2_seed7_result.txt'
        result.write_text('A_G: 0.71\nA_P: 0.72\nA_U: 0.73\nO_bar: 0.72\n')
        methods = METHOD_ORDER
        results = collect(str(self.base), 7, methods)
        self.assertEqual(results[('clipast', 'biomedclip_ast')][2]['A_G'], 0.71)
        md = build_markdown(results, 'Fed-COVID-XR', methods)
        html = build_html(results, methods, 'Fed-COVID-XR')
        for table in (md, html):
            self.assertIn('FedAvg + CLIP-AST†', table)
            self.assertIn('0.7100', table)
            self.assertIn('Fed-COVID-XR', table)
        self.assertNotIn('Fed-ISIC2019', html)


if __name__ == '__main__':
    unittest.main()
