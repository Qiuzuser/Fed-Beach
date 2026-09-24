"""CPU regression tests for the shared CLIP/VLM benchmark protocol."""

import copy
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from util.traineval import test as clip_test
from alg.fedsalora import fedsalora
from alg.fedsalora_vlm import fedsalora_vlm
from alg.algs_vlm import VLM_ALGORITHMS, get_vlm_algorithm
from alg.fedselect import _local_alt, _MaskLocalAltSGD
from datautil.prepare_data_vlm import _load_slake_split
from main_leave_one_out import run_single_experiment
# Load the existing CPU metric fixtures.
from tests import test_clip_metrics as clip_tests
from tests import test_vlm_metrics as vlm_tests
from main_vlm import _parallel_train_round, parse_args as vlm_args
from tests.test_clip_metrics import FakeAlgorithm as ClipAlgorithm
from tests.test_vlm_metrics import FakeAlgorithm as VLMAlgorithm
from util.clip_efficiency import CLIPEfficiencyTracker
from util.evalandprint import evalandprint, load_resume, _efficiency_columns
from util.evalandprint_vlm import evalandprint_vlm, load_vlm_resume, _fingerprint
from tools.aggregate_results import _parse_metrics_csv, _parse_result_txt


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkProtocolTests(unittest.TestCase):
    def test_vlm_cli_registry_and_checkpoint_compatibility_after_cleanup(self):
        expected = {
            'fedavg_vlm', 'fedavglora_vlm', 'fedsalora_vlm', 'fedpego_vlm',
            'promptfl_vlm', 'fedpgp_vlm', 'trip_vlm', 'feddat_vlm', 'c2a_vlm',
            'fedsdaf_vlm', 'selectivelayer_vlm', 'subflot_vlm', 'spider_vlm',
        }
        self.assertEqual(set(VLM_ALGORITHMS), expected)
        self.assertEqual(len(VLM_ALGORITHMS), len(expected))
        historical_defaults = {
            'n_prefix_tokens': 20, 'prompt_layer_list': None, 'fedselect_frac': .25,
            'fedselect_probe': 2, 'surgical_n_layers': 8,
        }
        for method in expected:
            with self.subTest(method=method):
                args = vlm_args(['--alg', method])
                self.assertEqual(get_vlm_algorithm(args.alg).__name__, method)
                for key in historical_defaults:
                    self.assertFalse(hasattr(args, key))
                legacy = copy.deepcopy(args)
                for key, value in historical_defaults.items():
                    setattr(legacy, key, value)
                self.assertEqual(_fingerprint(args), _fingerprint(legacy))
                legacy.n_prefix_tokens = 21
                self.assertNotEqual(_fingerprint(args), _fingerprint(legacy))

    def test_vlm_cli_rejects_retired_methods_and_options(self):
        for method in ('zeroshot_vlm', 'ffalora_vlm', 'fedpeptao_vlm', 'llmadapter_vlm',
                       'bitfit_vlm', 'fedselect_vlm', 'surgicalft_vlm'):
            with self.subTest(method=method), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    vlm_args(['--alg', method])
                self.assertEqual(raised.exception.code, 2)
                with self.assertRaises(NotImplementedError):
                    get_vlm_algorithm(method)
        for name, value in (('n_prefix_tokens', '20'), ('prompt_layer_list', '0'),
                            ('fedselect_frac', '.25'), ('fedselect_probe', '2'),
                            ('surgical_n_layers', '8')):
            with self.subTest(option=name), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    vlm_args(['--' + name, value])
                self.assertEqual(raised.exception.code, 2)

    def test_all_clip_evaluators_use_dataset_balanced_accuracy(self):
        class PredictNegative(nn.Module):
            def forward(self, x, client_id=None):
                logits = torch.tensor([[1., 0.]]).repeat(len(x), 1)
                return logits if client_id is None else (logits, logits)

        loader = [(torch.zeros(8, 1), torch.zeros(8, dtype=torch.long)),
                  (torch.zeros(2, 1), torch.tensor([0, 1]))]
        self.assertEqual(clip_test(PredictNegative(), loader, nn.CrossEntropyLoss(), 'cpu')[1], .5)

    def test_small_maxima_save_and_cumulative_gains_reset_patience_after_resume(self):
        for kind in ('clip', 'vlm'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(io.StringIO()):
                path = str(Path(tmp) / 'run.pth')
                args = (clip_tests.CLIPMetricTests().make_args() if kind == 'clip'
                        else vlm_tests.VLMValidationTests().make_args())
                cls = ClipAlgorithm if kind == 'clip' else VLMAlgorithm
                alg = cls(args)
                best, bad = None, 0
                best_acc, best_test = [0.] * 3, [0.] * 3
                tracker = CLIPEfficiencyTracker(alg, [0, 1]) if kind == 'clip' else None
                for index, value in enumerate((.8, .8005, .8011, .8011)):
                    alg.server_scores = {'v0': value, 'v1': value,
                                         't0': .1, 't1': .2, 'unseen': .3}
                    alg.client_scores = {(0, 'v0'): value, (1, 'v1'): value,
                                         (0, 'tr0'): .9, (1, 'tr1'): .9,
                                         (0, 't0'): .4, (1, 't1'): .5}
                    round_num = 5 * (index + 1)
                    if kind == 'clip':
                        for _ in range(5):
                            tracker.complete_round()
                        result = evalandprint(
                            args, alg, ['tr0', 'tr1', None], ['v0', 'v1', None],
                            ['t0', 't1', None], path, best_acc, best_test,
                            round_num - 1, False, bad, best, tracker)
                        best_acc, best_test, _, bad, best, _ = result
                    else:
                        result = evalandprint_vlm(
                            args, alg, [None, None], ['v0', 'v1'], ['t0', 't1'],
                            path, best, {0: 0., 1: 0.}, round_num - 1, False, bad)
                        best, bad = result[0], result[3]
                    saved = torch.load(path, weights_only=False)
                    self.assertEqual(saved['best_round'], (5, 10, 15, 15)[index])
                    self.assertEqual(bad, (0, 1, 0, 1)[index])
                    self.assertAlmostEqual(alg.early_stop_ref,
                                           (.8, .8, .8011, .8011)[index])
                    if index == 1:
                        restored = cls(args)
                        if kind == 'clip':
                            tracker = CLIPEfficiencyTracker(restored, [0, 1])
                            resumed = load_resume(restored, path, tracker)
                        else:
                            resumed = load_vlm_resume(restored, path)
                        self.assertAlmostEqual(resumed['best_val_mean'], .8005)
                        self.assertAlmostEqual(restored.early_stop_ref, .8)
                        alg = restored

    def test_costs_use_stop_round_while_scores_use_best_round(self):
        args = clip_tests.CLIPMetricTests().make_args(iters=200, wk_iters=1, eval_every=5,
                                          patience=1, min_train_rounds=10)
        args.resume = False

        class FallingValidation(ClipAlgorithm):
            def client_train(self, cid, loader, round_num):
                value = .8 if round_num < 5 else .7
                self.server_scores = {'v0': value, 'v1': value,
                                      't0': .2, 't1': .4, 'unseen': .1}
                self.client_scores = {(i, name): value for i in (0, 1)
                                      for name in ('tr0', 'tr1', 'v0', 'v1', 't0', 't1')}

        def data(data_args):
            data_args.unseen_data = 'unseen'
            return ['tr0', 'tr1', None], ['v0', 'v1', None], ['t0', 't1', None]

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args.save_path = tmp
            with patch('main_leave_one_out.get_data', return_value=data), \
                    patch('main_leave_one_out.algs.get_algorithm_class', return_value=FallingValidation):
                result = run_single_experiment(args, 2)
            self.assertEqual(result['best_round'], 5)
            self.assertEqual(result['stopped_round'], 10)
            best_bytes = result['best_efficiency']['overall']['cumulative_upload_bytes']
            final_bytes = result['efficiency']['overall']['cumulative_upload_bytes']
            self.assertEqual(final_bytes, best_bytes * 2)
            stem = Path(tmp) / 'fedavg_tiny_unseen2_seed7'
            for parsed in (_parse_result_txt(str(stem) + '_result.txt'),
                           _parse_metrics_csv(str(stem) + '_metrics.csv')):
                self.assertEqual(parsed['best_round'], 5)
                self.assertEqual(parsed['stopped_round'], 10)
                self.assertEqual(parsed['cumulative_upload_bytes'], final_bytes)

    def test_full_biomedclip_reference_is_independent_of_resident_model_size(self):
        small, large = nn.Linear(2, 2), nn.Linear(8, 2)
        small.full_biomedclip_params = large.full_biomedclip_params = 1000
        alg = SimpleNamespace(client_model=[small, large], client_weight=[.5, .5])
        tracker = CLIPEfficiencyTracker(alg)
        snapshot = tracker.snapshot()
        headers, values = _efficiency_columns(tracker, snapshot)
        metrics = dict(zip(headers, values))
        self.assertEqual(metrics['reference_total_params'], 1000)
        self.assertAlmostEqual(float(metrics['trainable_percentage']), 1.2)
        self.assertEqual(metrics['deployed_total_params'], 12)

    def test_vlm_reports_final_costs_with_best_checkpoint_scores(self):
        import main_vlm

        class Loader(str):
            dataset = [None]

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args = vlm_args(['--save_path', tmp, '--patience', '1', '--min_train_rounds', '10'])
            args.n_clients = 2
            alg = VLMAlgorithm(args)
            alg.n_gpus = 1
            alg.server_aggre = lambda: None

            def data(data_args):
                data_args.unseen_data = Loader('unseen')
                return ([Loader('tr0'), Loader('tr1')], [Loader('v0'), Loader('v1')],
                        [Loader('t0'), Loader('t1')])

            def train(_alg, _loaders, index, _clients, _epochs):
                value = .8 if index < 5 else .7
                alg.server_scores = {'v0': value, 'v1': value, 't0': .2, 't1': .4, 'unseen': .1}
                alg.client_scores = {(0, 'v0'): value, (1, 'v1'): value,
                                     (0, 't0'): .5, (1, 't1'): .6}
                alg.efficiency.update(upload_bytes=10 * (index + 1),
                                      download_bytes=20 * (index + 1),
                                      communication_bytes=30 * (index + 1))
                return {0: .1, 1: .1}

            with patch.object(main_vlm, 'parse_args', return_value=args), \
                    patch.object(main_vlm, 'N_VLM_CLIENTS', 2), \
                    patch.object(main_vlm, 'CLIENT_NAMES', ['A', 'B']), \
                    patch.object(main_vlm, 'fed_slake_vlm', side_effect=data), \
                    patch.object(main_vlm, 'get_vlm_algorithm', return_value=lambda _: alg), \
                    patch.object(main_vlm, '_parallel_train_round', side_effect=train), \
                    patch.object(main_vlm, '_plot_loss_curve'):
                main_vlm.main()
            text = next(Path(tmp).glob('*_result.txt')).read_text()
            self.assertIn('Best round: 5', text)
            self.assertIn('Actual training rounds: 10', text)
            self.assertIn('Comm. total:               300.00 B', text)
            best = torch.load(Path(tmp) / f'fedavglora_vlm_r{args.lora_r}_seed0.pth', weights_only=False)
            self.assertEqual(best['efficiency']['communication_bytes'], 150)

    def test_fedsa_collects_only_visible_b_once_per_evaluation(self):
        class LoRAModel(nn.Module):
            def __init__(self, b):
                super().__init__()
                self.lora_A = nn.Parameter(torch.zeros(1))
                self.lora_B = nn.Parameter(torch.tensor([float(b)]))

        alg = fedsalora.__new__(fedsalora)
        nn.Module.__init__(alg)
        alg.server_model = LoRAModel(0)
        alg.client_model = [LoRAModel(2), LoRAModel(float('nan')), LoRAModel(4)]
        alg.client_weight = [.25, 0., .75]
        alg.args = SimpleNamespace(device='cpu', alg='fedsalora')
        alg.loss_fun = nn.CrossEntropyLoss()
        tracker = CLIPEfficiencyTracker(alg, [0, 2])
        tracker.complete_round()
        tracker.record_evaluation()
        self.assertEqual(alg.server_model.lora_B.item(), 3.)
        self.assertEqual(alg.client_model[0].lora_B.item(), 2.)
        self.assertEqual(alg.client_model[2].lora_B.item(), 4.)
        with patch('alg.fedsalora.test', return_value=(0., .5)), \
                patch.object(alg, 'prepare_global_evaluation', wraps=alg.prepare_global_evaluation) as prepare:
            for _ in range(5):
                alg.server_eval(None)
            prepare.assert_not_called()
        stats = tracker.snapshot()['overall']
        self.assertEqual(stats['evaluation_upload_bytes'], 8)
        self.assertEqual(stats['cumulative_upload_bytes'], 16)
        tracker.record_evaluation()
        self.assertEqual(tracker.snapshot()['overall']['evaluation_upload_bytes'], 16)
        self.assertNotIn(1, tracker.snapshot()['clients'])

    def test_vlm_fedsa_b_uploads_at_evaluation_only(self):
        alg = fedsalora_vlm.__new__(fedsalora_vlm)
        nn.Module.__init__(alg)
        alg.args = SimpleNamespace(n_clients=2, train_sample_counts=[1, 3])
        alg.client_adapters = [{'lora_A': torch.tensor([1.]), 'lora_B': torch.tensor([b])}
                               for b in (2., 4.)]
        alg.server_adapter = copy.deepcopy(alg.client_adapters[0])
        alg._efficiency_lock = threading.Lock()
        alg._upload_bytes = 0
        alg.server_aggre()
        self.assertEqual(alg._upload_bytes, 0)
        self.assertEqual(alg.communication_upload_bytes(0), 4)
        alg.prepare_global_evaluation()
        self.assertEqual(alg._upload_bytes, 8)
        self.assertEqual(alg.server_adapter['lora_B'].item(), 3.)
        self.assertEqual(alg.client_adapters[0]['lora_B'].item(), 2.)

    def test_slake_keeps_both_languages(self):
        rows = [{'q_lang': language, 'location': 'Lung', 'modality': 'X-Ray',
                 'img_name': 'image.jpg', 'question': question, 'answer': answer}
                for language, question, answer in [('en', 'Normal?', 'yes'),
                                                    ('zh', '正常吗？', '是')]]
        clients = _load_slake_split(rows, '/unused', 'train')
        self.assertEqual(len(clients[0]), 2)
        self.assertEqual(clients[0][1]['answer'], '是')

    def test_local_training_is_one_complete_pass_and_failures_propagate(self):
        args = vlm_args([])
        self.assertEqual((args.iters, args.local_epochs, args.batch), (200, 1, 16))
        self.assertEqual((args.eval_every, args.patience, args.min_train_rounds), (5, 8, 50))
        calls = []

        def train(cid, loader, round_idx, gpu_id, local_steps):
            calls.append((cid, local_steps))
            return 0., 0.

        alg = SimpleNamespace(n_gpus=1, client_train=train)
        _parallel_train_round(alg, [[], []], 0, 2)
        self.assertCountEqual(calls, [(0, None), (1, None)])
        with patch.object(alg, 'client_train', side_effect=RuntimeError('OOM')):
            with self.assertRaisesRegex(RuntimeError, 'cannot be aggregated'):
                _parallel_train_round(alg, [[]], 0, 1)

        class Loader(list):
            passes = 0

            def __iter__(self):
                self.passes += 1
                return super().__iter__()

        model = nn.Linear(1, 2)
        loader = Loader([(torch.ones(2, 1), torch.tensor([0, 1]))] * 3)
        masks = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
        opt = _MaskLocalAltSGD(model.parameters(), masks, lr=.1)
        with patch.object(opt, 'step', wraps=opt.step) as step:
            _local_alt(model, nn.CrossEntropyLoss(), opt, loader, 'cpu')
        # FedSelect preserves official LocalAlt: one private + one shared pass.
        self.assertEqual(loader.passes, 2)
        self.assertEqual(step.call_count, 6)

    def test_unified_vlm_launcher_arguments_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / 'python-stub'
            stub.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
            stub.chmod(0o700)
            env = dict(os.environ, VLM_PYTHON=str(stub), VLM_SAVE_DIR=tmp)
            result = subprocess.run(['bash', 'run_vlm_benchmark.sh', '0', 'all'],
                                    cwd=ROOT, env=env, capture_output=True, text=True, check=True)
            calls = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(calls), 13)
        for args in calls:
            for flag, expected in {'iters': '200', 'local_epochs': '1', 'batch': '16',
                                   'eval_every': '5', 'patience': '8', 'min_train_rounds': '50'}.items():
                self.assertEqual(args[args.index('--' + flag) + 1], expected)


if __name__ == '__main__':
    unittest.main()
