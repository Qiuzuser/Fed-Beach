#!/usr/bin/env python3
"""Focused CPU tests for leave-one-out CLIP metrics and resume state."""

import copy
import csv
import random
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

import util.evalandprint as eval_module
import util.modelsel as modelsel_module
from alg.faaclip import faaclip
from alg.facmic import facmic
from alg.fedmedclip import fedmedclip_full
from alg.lppp import lppp
from main_leave_one_out import (
    _seed_single_experiment,
    _should_evaluate,
    _write_single_result,
    parse_args,
    run_single_experiment,
)
from tools.aggregate_results import build_markdown, collect
from util.clip_efficiency import CLIPEfficiencyTracker
from util.evalandprint import (
    _early_stop_due,
    _last_ckpt_path,
    _server_eval_for_client,
    evalandprint,
    load_resume,
    save_last_checkpoint,
)


class FakeAlgorithm:
    def __init__(self, args, server_scores=None, client_scores=None):
        self.args = args
        self.server_model = nn.Linear(1, 1)
        self.client_model = [nn.Linear(1, 1) for _ in range(args.n_clients)]
        self.client_weight = [0.5, 0.5, 0.0]
        self.optimizers = [
            torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
            for model in self.client_model
        ]
        self.selected_clients = [0, 1]
        self.server_scores = server_scores or {}
        self.client_scores = client_scores or {}
        self.server_calls = []
        self.client_calls = []
        self.train_rounds = []
        self.aggregation_calls = 0

    def client_train(self, client_idx, _loader, round_num):
        self.train_rounds.append((client_idx, round_num))

    def server_aggre(self):
        self.aggregation_calls += 1

    def server_eval(self, loader):
        self.server_calls.append(loader)
        return 0.0, self.server_scores[loader]

    def client_eval(self, client_idx, loader):
        self.client_calls.append((client_idx, loader))
        return 0.0, self.client_scores[(client_idx, loader)]


class PrivateStateAlgorithm(FakeAlgorithm):
    def __init__(self, args):
        super().__init__(args)
        self.private_modules = nn.ModuleList([
            nn.Linear(1, 1) for _ in range(args.n_clients)
        ])
        self.optimizers = [
            torch.optim.SGD(
                [*model.parameters(), *private.parameters()],
                lr=0.1, momentum=0.9,
            )
            for model, private in zip(self.client_model, self.private_modules)
        ]

    def clip_checkpoint_state_dict(self):
        return {
            'version': 1,
            'private_modules': [
                module.state_dict() for module in self.private_modules
            ],
        }

    def validate_clip_checkpoint_state_dict(self, state):
        if state.get('version') != 1:
            raise ValueError('bad private state version')
        saved = state.get('private_modules')
        if not isinstance(saved, list) or len(saved) != len(self.private_modules):
            raise ValueError('bad private module count')
        for module, module_state in zip(self.private_modules, saved):
            current = module.state_dict()
            if set(module_state) != set(current):
                raise ValueError('bad private module keys')
            if any(module_state[key].shape != current[key].shape for key in current):
                raise ValueError('bad private module shapes')

    def load_clip_checkpoint_state_dict(self, state):
        self.validate_clip_checkpoint_state_dict(state)
        for module, module_state in zip(
                self.private_modules, state['private_modules']):
            module.load_state_dict(module_state)


class CLIPMetricTests(unittest.TestCase):
    def test_protocol_defaults_and_five_round_schedule(self):
        args = parse_args([])
        self.assertEqual(args.batch, 32)
        self.assertEqual(args.eval_every, 5)
        self.assertEqual(args.patience, 8)
        self.assertEqual(args.min_train_rounds, 50)
        self.assertEqual(args.min_delta, 0.001)
        self.assertEqual(
            [round_num for round_num in range(1, 13)
             if _should_evaluate(round_num, 12, args.eval_every)],
            [5, 10, 12],
        )

    def test_eight_miss_patience_waits_until_round_fifty(self):
        self.assertFalse(_early_stop_due(7, 50, 8, 50))
        self.assertFalse(_early_stop_due(8, 49, 8, 50))
        self.assertTrue(_early_stop_due(8, 50, 8, 50))
        self.assertFalse(_early_stop_due(100, 100, 0, 50))

    def test_improvement_collects_checkpoint_and_efficiency_once(self):
        args = self.make_args()
        algorithm = FakeAlgorithm(
            args,
            {'v0': 0.2, 'v1': 0.4, 't0': 0.3, 't1': 0.5,
             'unseen': 0.6},
            {(0, 'tr0'): 0.1, (1, 'tr1'): 0.2,
             (0, 'v0'): 0.3, (1, 'v1'): 0.5,
             (0, 't0'): 0.4, (1, 't1'): 0.6},
        )
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(eval_module, '_collect_state',
                             wraps=eval_module._collect_state) as collect, \
                patch.object(tracker, 'snapshot',
                             wraps=tracker.snapshot) as snapshot:
            save_path = str(Path(tmp) / 'run.pth')
            evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], save_path, [0.0] * 3, [0.0] * 3,
                0, False, tracker=tracker,
                best_val_metrics={'G_val': None, 'P_val': None, 'X_val': None},
            )
            self.assertTrue(Path(save_path).exists())
            self.assertTrue(Path(_last_ckpt_path(save_path)).exists())
            self.assertEqual(collect.call_count, 1)
            self.assertEqual(snapshot.call_count, 1)

    def test_fold_saves_every_ten_rounds_with_five_round_eval_and_per_round_loss(self):
        args = self.make_args(iters=12, wk_iters=1, eval_every=5,
                              checkpoint_every=10, record_details=True,
                              min_train_rounds=50)
        args.resume = False
        server = {
            'v0': 0.2, 'v1': 0.4,
            't0': 0.3, 't1': 0.5,
            'unseen': 0.6,
        }
        clients = {
            (0, 'tr0'): 0.1, (1, 'tr1'): 0.2,
            (0, 'v0'): 0.4, (1, 'v1'): 0.6,
            (0, 't0'): 0.5, (1, 't1'): 0.7,
        }
        instances = []

        class FakeLoader(str):
            dataset = [0]

        def data_factory(data_args):
            data_args.unseen_data = 'unseen'
            return (
                [FakeLoader('tr0'), FakeLoader('tr1'), None],
                ['v0', 'v1', None],
                ['t0', 't1', None],
            )

        def algorithm_factory(algorithm_args):
            algorithm = FakeAlgorithm(algorithm_args, server, clients)
            original_train = algorithm.client_train

            def train_with_loss(*call_args):
                original_train(*call_args)
                return (0.25, 0.5)

            algorithm.client_train = train_with_loss
            instances.append(algorithm)
            return algorithm

        saved_latest_rounds = []
        saved_best_rounds = []
        original_save = torch.save

        def record_save(state, path, **kwargs):
            target = saved_latest_rounds if str(path).endswith('_last.pth') else saved_best_rounds
            target.append(state['completed_round'])
            return original_save(state, path, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            args.save_path = tmp
            with patch('main_leave_one_out.get_data', return_value=data_factory), \
                    patch('main_leave_one_out.algs.get_algorithm_class',
                          return_value=algorithm_factory), \
                    patch('util.clip_recording.write_run_config'), \
                    patch('util.clip_recording.refresh_curves'), \
                    patch.object(eval_module.torch, 'save', side_effect=record_save):
                run_single_experiment(args, 2)

            latest_path = Path(tmp) / 'fedavg_tiny_unseen2_seed7_last.pth'
            latest = torch.load(
                latest_path, map_location='cpu', weights_only=False)
            with (Path(tmp) / 'fedavg_tiny_unseen2_seed7_training.csv').open() as stream:
                training_rows = list(csv.DictReader(stream))
            with (Path(tmp) / 'fedavg_tiny_unseen2_seed7_metrics.csv').open() as stream:
                evaluation_rounds = [int(row['round']) for row in csv.DictReader(stream)]

        self.assertEqual(
            instances[0].train_rounds,
            [(cid, rnd) for rnd in range(12) for cid in (0, 1)],
        )
        self.assertEqual(instances[0].aggregation_calls, 12)
        self.assertEqual(saved_latest_rounds, [10, 12])
        self.assertEqual(saved_best_rounds, [5])
        self.assertEqual(evaluation_rounds, [5, 10, 12])
        self.assertEqual([(int(row['round']), int(row['client'])) for row in training_rows],
                         [(rnd, cid) for rnd in range(1, 13) for cid in (0, 1)])
        self.assertEqual(latest['completed_round'], 12)
        self.assertEqual(latest['efficiency']['completed_rounds'], 12)
        self.assertEqual(
            latest['efficiency']['overall']['cumulative_upload_bytes'], 192)

    def test_best_saves_small_x_improvement_between_latest_saves(self):
        args = self.make_args(iters=200, min_train_rounds=50, patience=8)
        algorithm = FakeAlgorithm(
            args, {'v0': .4, 'v1': .4, 't0': .5, 't1': .5, 'unseen': .6},
            {(cid, name): .4 for cid in (0, 1)
             for name in (f'tr{cid}', f'v{cid}', f't{cid}')})
        best_acc, best_tacc, bad, best, metrics = [0.] * 3, [0.] * 3, 0, None, {}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'run.pth')
            for rnd in (5, 10, 15):
                if rnd == 15:
                    algorithm.server_scores.update(v0=.4005, v1=.4005)
                    algorithm.client_scores.update({(cid, f'v{cid}'): .4005 for cid in (0, 1)})
                best_acc, best_tacc, _, bad, best, stop = evalandprint(
                    args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                    ['t0', 't1', None], path, best_acc, best_tacc, rnd - 1,
                    False, bad, best, best_val_metrics=metrics,
                    save_latest=(rnd % 10 == 0))
                self.assertFalse(stop)
                if rnd == 5:
                    self.assertFalse(Path(_last_ckpt_path(path)).exists())
            latest = torch.load(_last_ckpt_path(path), weights_only=False)
            selected = torch.load(path, weights_only=False)
        self.assertEqual(latest['completed_round'], 10)
        self.assertEqual(selected['best_round'], 15)
        self.assertAlmostEqual(selected['X_val'], .4005)
        self.assertAlmostEqual(selected['early_stop_ref'], .4)

    def test_early_stop_saves_latest_outside_checkpoint_schedule(self):
        args = self.make_args(iters=200, min_train_rounds=50, patience=1)
        algorithm = FakeAlgorithm(
            args, {'v0': .4, 'v1': .4, 't0': .5, 't1': .5, 'unseen': .6},
            {(cid, name): .4 for cid in (0, 1)
             for name in (f'tr{cid}', f'v{cid}', f't{cid}')})
        metrics = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'run.pth')
            result = evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], path, [0.] * 3, [0.] * 3, 4, False,
                best_val_metrics=metrics, save_latest=False)
            result = evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], path, result[0], result[1], 54, False,
                result[3], result[4], best_val_metrics=metrics, save_latest=False)
            latest = torch.load(_last_ckpt_path(path), weights_only=False)
            selected = torch.load(path, weights_only=False)
        self.assertTrue(result[-1])
        self.assertEqual(latest['completed_round'], 55)
        self.assertEqual(selected['best_round'], 5)

    def test_fedselect_mask_updates_follow_zero_based_round_contract(self):
        from alg.fedselect import _get_mask_from_delta
        from tests.test_clip_fedselect import FedSelectTests
        fixture = FedSelectTests()
        algorithm, loaders = fixture.algorithm()
        with patch('alg.fedselect._get_mask_from_delta', wraps=_get_mask_from_delta) as update:
            for _ in range(3):
                fixture.round(algorithm, loaders)
            self.assertEqual(update.call_count, 0)
            fixture.round(algorithm, loaders)
            self.assertEqual(update.call_count, len(algorithm.visible))

    def test_each_fold_reseeds_all_rngs_independently(self):
        args = self.make_args()
        _seed_single_experiment(args)
        expected = (
            torch.rand(2), np.random.rand(2), random.random(),
            args.random_state.rand(2),
        )
        torch.rand(10)
        np.random.rand(10)
        random.random()
        args.random_state.rand(10)
        _seed_single_experiment(args)
        actual = (
            torch.rand(2), np.random.rand(2), random.random(),
            args.random_state.rand(2),
        )
        torch.testing.assert_close(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])
        np.testing.assert_array_equal(actual[3], expected[3])

    @staticmethod
    def make_args(**overrides):
        values = dict(
            n_clients=3,
            unseen_client=2,
            unseen_data='unseen',
            client_label_names=None,
            device='cpu',
            alg='fedavg',
            model='tiny',
            dataset='tinyset',
            seed=7,
            batch=32,
            iters=100,
            lr=0.1,
            wk_iters=2,
            eval_every=5,
            patience=1,
            min_train_rounds=2,
            min_delta=0.001,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_x_is_only_improvement_signal_and_nonbest_tests_are_blank(self):
        args = self.make_args()
        server_scores = {
            'v0': 0.2, 'v1': 0.6,
            't0': 0.5, 't1': 0.7,
            'unseen': 0.9,
        }
        client_scores = {
            (0, 'tr0'): 0.1, (1, 'tr1'): 0.2,
            (0, 'v0'): 0.4, (1, 'v1'): 0.8,
            (0, 't0'): 0.3, (1, 't1'): 0.9,
        }
        algorithm = FakeAlgorithm(args, server_scores, client_scores)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        best_metrics = {'G_val': None, 'P_val': None, 'X_val': None}

        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'run.pth')
            result = evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], save_path, [0.0] * 3, [0.0] * 3,
                0, False, tracker=tracker, best_val_metrics=best_metrics,
            )
            self.assertAlmostEqual(result[4], 0.5)
            self.assertFalse(result[-1])

            best = torch.load(save_path, map_location='cpu', weights_only=False)
            self.assertEqual(best['protocol_version'], 3)
            self.assertEqual(best['best_round'], 1)
            self.assertAlmostEqual(best['G_val'], 0.4)
            self.assertAlmostEqual(best['P_val'], 0.6)
            self.assertAlmostEqual(best['X_val'], 0.5)
            self.assertAlmostEqual(best['A_G'], 0.6)
            self.assertAlmostEqual(best['A_P'], 0.6)
            self.assertAlmostEqual(best['A_U'], 0.9)
            self.assertAlmostEqual(best['O_bar'], 0.7)
            self.assertEqual(best['best_efficiency']['completed_rounds'], 1)

            test_server_calls = len([
                loader for loader in algorithm.server_calls
                if loader in {'t0', 't1', 'unseen'}
            ])
            test_client_calls = len([
                loader for _, loader in algorithm.client_calls
                if loader in {'t0', 't1'}
            ])
            # G improves sharply, but P falls enough that X does not improve.
            # This must not trigger test evaluation or model selection.
            algorithm.server_scores.update({'v0': 0.9, 'v1': 0.9})
            algorithm.client_scores.update({(0, 'v0'): 0.0, (1, 'v1'): 0.0})
            tracker.complete_round()
            result = evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], save_path, result[0], result[1],
                1, False, result[3], result[4], tracker, best_metrics,
            )
            self.assertTrue(result[-1])
            self.assertEqual(test_server_calls, len([
                loader for loader in algorithm.server_calls
                if loader in {'t0', 't1', 'unseen'}
            ]))
            self.assertEqual(test_client_calls, len([
                loader for _, loader in algorithm.client_calls
                if loader in {'t0', 't1'}
            ]))
            frozen_best = torch.load(
                save_path, map_location='cpu', weights_only=False)
            latest = torch.load(
                _last_ckpt_path(save_path), map_location='cpu',
                weights_only=False)
            self.assertEqual(
                frozen_best['best_efficiency']['completed_rounds'], 1)
            self.assertEqual(
                frozen_best['efficiency']['completed_rounds'], 1)
            self.assertEqual(
                latest['efficiency']['completed_rounds'], 2)

            with open(Path(tmp) / 'run_metrics.csv', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]['round'], '1')
            self.assertEqual(rows[0]['val_acc_mean'], rows[0]['X_val'])
            self.assertEqual(rows[0]['batch'], '32')
            self.assertEqual(rows[0]['trainable_params_C0'], '2')
            self.assertEqual(rows[1]['round'], '2')
            self.assertEqual(rows[1]['is_best'], '0')
            self.assertEqual(rows[1]['A_G'], '')
            self.assertEqual(rows[1]['A_P'], '')
            self.assertEqual(rows[1]['A_U'], '')
            self.assertEqual(rows[1]['O_bar'], '')

    def test_first_zero_x_always_improves(self):
        args = self.make_args(patience=8, min_train_rounds=50)
        server = {'v0': 0.0, 'v1': 0.0, 't0': 0.0, 't1': 0.0,
                  'unseen': 0.0}
        clients = {
            (0, 'tr0'): 0.0, (1, 'tr1'): 0.0,
            (0, 'v0'): 0.0, (1, 'v1'): 0.0,
            (0, 't0'): 0.0, (1, 't1'): 0.0,
        }
        algorithm = FakeAlgorithm(args, server, clients)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'zero.pth')
            result = evalandprint(
                args, algorithm, ['tr0', 'tr1', None], ['v0', 'v1', None],
                ['t0', 't1', None], save_path, [0.0] * 3, [0.0] * 3,
                0, False,
            )
            self.assertEqual(result[4], 0.0)
            self.assertTrue(Path(save_path).exists())
            self.assertFalse(result[-1])

    def test_faaclip_and_facmic_targets_never_use_unseen_data(self):
        visible_loaders = [[('visible-0', 0)], [('visible-1', 1)], None]
        for algorithm_type in (faaclip, facmic):
            with self.subTest(algorithm=algorithm_type.__name__):
                algorithm = algorithm_type.__new__(algorithm_type)
                nn.Module.__init__(algorithm)
                algorithm.args = SimpleNamespace(
                    n_clients=3, unseen_client=2,
                    unseen_data=[('held-out', 2)],
                )
                algorithm._train_loaders = list(visible_loaders)
                target_batch = next(algorithm._target_iter_factory(0)())
                self.assertEqual(target_batch[0], 'visible-1')

    def test_covid_text_features_are_cached_and_returned_as_copies(self):
        class FakeTextModel:
            def eval(self):
                return self

            def encode_text(self, texts):
                return torch.tensor([[3.0, 4.0] for _ in texts])

        calls = []
        fake_open_clip = SimpleNamespace(
            create_model_and_transforms=lambda _name: (
                calls.append('load') or FakeTextModel(), None, None),
            get_tokenizer=lambda _name: lambda texts: texts,
        )
        modelsel_module._TEXT_FEATURE_CACHE.clear()
        with patch.dict(sys.modules, {'open_clip': fake_open_clip}):
            first = modelsel_module._build_text_features(['normal'], 'cpu')
            first.zero_()
            second = modelsel_module._build_text_features(['normal'], 'cpu')
        self.assertEqual(calls, ['load'])
        torch.testing.assert_close(second, torch.tensor([[0.6, 0.8]]))
        self.assertIsNot(first, second)

    def test_covid_text_features_restore_when_evaluation_raises(self):
        args = self.make_args(client_label_names=[['a'], ['b'], ['c']])
        algorithm = FakeAlgorithm(args)
        algorithm.server_model.text_features = torch.tensor([[9.0]])

        def fail(_loader):
            raise RuntimeError('evaluation failed')

        algorithm.server_eval = fail
        with patch('util.modelsel._build_text_features',
                   return_value=torch.tensor([[1.0]])):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                _server_eval_for_client(args, algorithm, 'v0', 0)
        torch.testing.assert_close(
            algorithm.server_model.text_features, torch.tensor([[9.0]]))

    def test_covid_class_tokens_restore_when_evaluation_raises(self):
        args = self.make_args(client_label_names=[['a'], ['b'], ['c']])
        algorithm = FakeAlgorithm(args)
        algorithm.server_model.register_buffer(
            'class_tokens', torch.tensor([[9, 9]]))
        algorithm.server_model.num_classes = 1

        def set_class_tokens(tokens):
            algorithm.server_model.class_tokens = tokens.clone()
            algorithm.server_model.num_classes = tokens.shape[0]

        algorithm.server_model.set_class_tokens = set_class_tokens

        def fail(_loader):
            raise RuntimeError('evaluation failed')

        algorithm.server_eval = fail
        with patch('util.modelsel._build_class_tokens',
                   return_value=torch.tensor([[1, 2], [3, 4]])):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                _server_eval_for_client(args, algorithm, 'v0', 0)
        torch.testing.assert_close(
            algorithm.server_model.class_tokens, torch.tensor([[9, 9]]))
        self.assertEqual(algorithm.server_model.num_classes, 1)

    def test_result_text_includes_config_and_best_efficiency(self):
        args = self.make_args()
        results = {
            'unseen_client': 2,
            'best_round': 10,
            'G_val': 0.4,
            'P_val': 0.6,
            'X_val': 0.5,
            'A_G': 0.3,
            'A_P': 0.7,
            'A_U': 0.2,
            'O_bar': 0.4,
            'efficiency': {
                'visible_client_ids': [0, 1],
                'clients': {
                    0: {'trainable_params': 2, 'total_params': 10,
                        'peak_cuda_bytes': 1024},
                    1: {'trainable_params': 3, 'total_params': 10,
                        'peak_cuda_bytes': 2048},
                },
                'overall': {
                    'deployed_trainable_params': 3,
                    'deployed_total_params': 10,
                    'total_across_visible_trainable_params': 5,
                    'total_across_visible_total_params': 20,
                    'cumulative_upload_bytes': 100,
                    'cumulative_download_bytes': 200,
                    'peak_cuda_bytes': 2048,
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / 'result.txt'
            _write_single_result(args, result_path, results)
            text = result_path.read_text()
        self.assertIn('Protocol version: 3', text)
        self.assertIn('Evaluate every: 5', text)
        self.assertIn('X_val: 0.5000', text)
        self.assertIn('Trainable Params (M / % of full BiomedCLIP): 0.00M (30.00%)', text)
        self.assertIn('Client 1 deployed parameters: 3/10', text)
        self.assertIn('Cumulative communication through stop: 300.00 B', text)
        self.assertIn('Overall peak memory: 2.00 KiB', text)

    def test_result_writer_rejects_missing_metrics(self):
        args = self.make_args()
        incomplete = {
            'unseen_client': 2, 'best_round': 1,
            'G_val': None, 'P_val': 0.2, 'X_val': 0.2,
            'A_G': 0.1, 'A_P': 0.2, 'A_U': 0.3, 'O_bar': 0.2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'G_val'):
                _write_single_result(args, Path(tmp) / 'result.txt', incomplete)

    def test_result_aggregation_discovers_folds_and_uses_measured_efficiency(self):
        template = (
            'Best round: {round_num}\n'
            'A_G (Global): 0.4\nA_P (Personalized): 0.5\n'
            'A_U (Unseen): 0.6\nO_bar (Overall): 0.5\n'
            'Deployed trainable parameters: 10 (20.000000%)\n'
            'Deployed total parameters: 50\n'
            'Cumulative communication through best: 1.00 KiB\n'
            'Overall peak memory: 2.00 KiB\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for unseen_id in (0, 4):
                path = root / (
                    f'fedavg_biomedclip_unseen{unseen_id}_seed0_result.txt')
                path.write_text(template.format(round_num=unseen_id + 1))
            results = collect(tmp, 0)
            self.assertEqual(sorted(results[('fedavg', 'biomedclip')]), [0, 4])
            markdown = build_markdown(results, 'Results')
        self.assertIn(
            '| FedAvg + Full-FT | Global | 0.00M (20.00±0.00%) | 2/2 |',
            markdown)
        self.assertIn('1.00 KiB±0.00 B', markdown)
        self.assertIn('2.00 KiB±0.00 B', markdown)

    def test_protocol_v2_resume_restores_full_state_and_rejects_legacy(self):
        args = self.make_args()
        args.random_state = np.random.RandomState(11)
        algorithm = FakeAlgorithm(args)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        algorithm.selected_clients = [1]
        algorithm.server_model.weight.data.fill_(3.0)
        algorithm.client_model[0].weight.data.fill_(4.0)

        torch.manual_seed(13)
        np.random.seed(17)
        random.seed(19)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'resume.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3,
                2, 0.4, tracker=tracker,
                best_val_metrics={'G_val': 0.3, 'P_val': 0.5, 'X_val': 0.4},
            )
            expected_rng = (
                torch.rand(1), np.random.rand(), random.random(),
                args.random_state.rand(),
            )

            algorithm.server_model.weight.data.zero_()
            algorithm.client_model[0].weight.data.zero_()
            algorithm.optimizers[0].param_groups[0]['lr'] = 9.0
            algorithm.selected_clients = []
            tracker.complete_round()
            torch.rand(2)
            np.random.rand(2)
            random.random()
            args.random_state.rand()

            resumed = load_resume(algorithm, save_path, tracker=tracker)
            self.assertEqual(resumed['start_iter'], 1)
            self.assertAlmostEqual(resumed['best_val_mean'], 0.4)
            self.assertEqual(algorithm.server_model.weight.item(), 3.0)
            self.assertEqual(algorithm.client_model[0].weight.item(), 4.0)
            self.assertEqual(algorithm.optimizers[0].param_groups[0]['lr'], 0.1)
            self.assertEqual(algorithm.selected_clients, [1])
            self.assertEqual(tracker.completed_rounds, 1)
            actual_rng = (
                torch.rand(1), np.random.rand(), random.random(),
                args.random_state.rand(),
            )
            torch.testing.assert_close(actual_rng[0], expected_rng[0])
            self.assertEqual(actual_rng[1:], expected_rng[1:])

            legacy_algorithm = FakeAlgorithm(args)
            before = legacy_algorithm.server_model.weight.detach().clone()
            torch.save({'completed_round': 9}, _last_ckpt_path(save_path))
            self.assertIsNone(load_resume(legacy_algorithm, save_path))
            torch.testing.assert_close(legacy_algorithm.server_model.weight, before)

    def test_resume_rejects_config_mismatch_before_mutation(self):
        args = self.make_args()
        algorithm = FakeAlgorithm(args)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'fingerprint.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3, 0, 0.2)
            algorithm.server_model.weight.data.fill_(17.0)
            algorithm.optimizers[0].param_groups[0]['lr'] = 0.75
            args.lr = 0.2

            self.assertIsNone(load_resume(algorithm, save_path))

        self.assertEqual(algorithm.server_model.weight.item(), 17.0)
        self.assertEqual(algorithm.optimizers[0].param_groups[0]['lr'], 0.75)

    def test_resume_rejects_old_isic_split_and_accepts_matching_split(self):
        args = self.make_args(dataset='fed_isic2019')
        algorithm = FakeAlgorithm(args)
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'isic_split.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3, 0, 0.2)
            args.dataset_split_protocol = 'isic2019_train80_test_halves_v1'
            algorithm.server_model.weight.data.fill_(17.0)
            self.assertIsNone(load_resume(algorithm, save_path))
            self.assertEqual(algorithm.server_model.weight.item(), 17.0)

            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3, 0, 0.2)
            algorithm.server_model.weight.data.fill_(23.0)
            self.assertIsNotNone(load_resume(algorithm, save_path))
            self.assertEqual(algorithm.server_model.weight.item(), 17.0)

    def test_target_algorithm_private_state_hooks_round_trip(self):
        def bare(module_type):
            instance = module_type.__new__(module_type)
            nn.Module.__init__(instance)
            return instance

        for algorithm_type, attribute in (
                (faaclip, 'adv'), (fedmedclip_full, 'client_mlps')):
            with self.subTest(algorithm=algorithm_type.__name__):
                algorithm = bare(algorithm_type)
                module = nn.Linear(2, 1)
                setattr(algorithm, attribute, nn.ModuleList([module]))
                if algorithm_type is fedmedclip_full:
                    algorithm.client_model = [nn.Linear(2, 1)]
                    algorithm.client_weight = [1.]
                    algorithm.completed_rounds = 0
                    algorithm.optimizer_rounds = [-1]
                    algorithm.last_payload_bytes = [{'upload': 0, 'download': 0}]
                state = copy.deepcopy(algorithm.clip_checkpoint_state_dict())
                expected = module.weight.detach().clone()
                module.weight.data.add_(10.0)
                algorithm.load_clip_checkpoint_state_dict(state)
                torch.testing.assert_close(module.weight, expected)

        class LPModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(2, 2)
                self.alpha_vec = nn.Parameter(torch.zeros(1, 2))
                self.register_buffer('text_weights', torch.eye(2))

            def get_sel_fea(self, images):
                return images

        features = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        labels = torch.tensor([0, 1])
        source = bare(lppp)
        source.args = SimpleNamespace(device='cpu')
        source.client_model = [LPModel()]
        source.client_model[0].train()
        source._extract_cache(0, [(features, labels)])
        self.assertTrue(source.client_model[0].training)
        source.client_model[0].eval()
        source._extract_cache(0, [(features, labels)])
        self.assertFalse(source.client_model[0].training)
        source.optimizers = [torch.optim.SGD(
            source.client_model[0].fc.parameters(), lr=0.25, momentum=0.9)]
        source._features = [features]
        source._labels = [labels]
        source._lr_alpha = [0.125]
        source._epoch = [12]
        source._inited = [True]
        source._cache_rng_state = [source._capture_cache_rng_state()]
        state = source.clip_checkpoint_state_dict()
        self.assertNotIn('features', state['clients'][0])
        self.assertNotIn('labels', state['clients'][0])

        restored = bare(lppp)
        restored.args = SimpleNamespace(device='cpu')
        restored.client_model = [LPModel()]
        restored.optimizers = [None]
        restored._features = [None]
        restored._labels = [None]
        restored._lr_alpha = [None]
        restored._epoch = [0]
        restored._inited = [False]
        restored._cache_rng_state = [None]
        restored.load_clip_checkpoint_state_dict(state)

        self.assertEqual(restored._inited, [True])
        self.assertEqual(restored._epoch, [12])
        self.assertEqual(restored._lr_alpha, [0.125])
        self.assertEqual(restored.optimizers[0].param_groups[0]['lr'], 0.25)
        self.assertIsNone(restored._features[0])
        self.assertIsNone(restored._labels[0])

        restored.client_model[0].fc.weight.data.fill_(42.0)
        restored.client_model[0].alpha_vec.data.fill_(24.0)
        with patch.object(restored, '_extract_cache',
                          return_value=(features, labels)), \
                patch.object(restored, '_cache_learning_rates',
                             return_value=(0.125, 0.25)):
            restored._rebuild_cache(0, [])
        torch.testing.assert_close(
            restored.client_model[0].fc.weight,
            torch.full_like(restored.client_model[0].fc.weight, 42.0))
        torch.testing.assert_close(
            restored.client_model[0].alpha_vec,
            torch.full_like(restored.client_model[0].alpha_vec, 24.0))

    def test_private_state_and_optimizer_round_trip(self):
        args = self.make_args()
        algorithm = PrivateStateAlgorithm(args)
        algorithm.private_modules[0].weight.data.fill_(7.0)
        loss = sum(parameter.square().sum()
                   for parameter in algorithm.private_modules[0].parameters())
        loss.backward()
        algorithm.optimizers[0].step()
        expected_private = algorithm.private_modules[0].weight.detach().clone()
        expected_momentum = next(iter(
            algorithm.optimizers[0].state.values()))['momentum_buffer'].clone()

        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'private.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3, 0, 0.2)
            algorithm.private_modules[0].weight.data.zero_()
            algorithm.optimizers[0].state.clear()
            algorithm.optimizers[0].param_groups[0]['lr'] = 9.0

            resumed = load_resume(algorithm, save_path)

        self.assertEqual(resumed['start_iter'], 1)
        torch.testing.assert_close(
            algorithm.private_modules[0].weight, expected_private)
        self.assertEqual(algorithm.optimizers[0].param_groups[0]['lr'], 0.1)
        actual_momentum = next(iter(
            algorithm.optimizers[0].state.values()))['momentum_buffer']
        torch.testing.assert_close(actual_momentum, expected_momentum)

    def test_failed_restore_rolls_back_all_mutated_state(self):
        args = self.make_args()
        algorithm = PrivateStateAlgorithm(args)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        algorithm.server_model.weight.data.fill_(3.0)
        algorithm.client_model[0].weight.data.fill_(4.0)
        algorithm.private_modules[0].weight.data.fill_(5.0)
        algorithm.selected_clients = [1]

        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'rollback.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3,
                0, 0.2, tracker=tracker)

            algorithm.server_model.weight.data.fill_(-3.0)
            algorithm.client_model[0].weight.data.fill_(-4.0)
            algorithm.private_modules[0].weight.data.fill_(-5.0)
            algorithm.selected_clients = []
            algorithm.optimizers[0].param_groups[0]['lr'] = 0.7
            tracker.complete_round()

            original_restore_rng = eval_module._restore_rng_state
            calls = 0

            def fail_once(algclass, state):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError('injected restore failure')
                return original_restore_rng(algclass, state)

            with patch('util.evalandprint._restore_rng_state', side_effect=fail_once):
                self.assertIsNone(load_resume(algorithm, save_path, tracker))

        self.assertEqual(algorithm.server_model.weight.item(), -3.0)
        self.assertEqual(algorithm.client_model[0].weight.item(), -4.0)
        self.assertEqual(algorithm.private_modules[0].weight.item(), -5.0)
        self.assertEqual(algorithm.selected_clients, [])
        self.assertEqual(algorithm.optimizers[0].param_groups[0]['lr'], 0.7)
        self.assertEqual(tracker.completed_rounds, 2)

    def test_resume_without_optimizers(self):
        args = self.make_args()
        algorithm = FakeAlgorithm(args)
        del algorithm.optimizers
        algorithm.server_model.weight.data.fill_(6.0)

        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'no_optimizer.pth')
            save_last_checkpoint(
                algorithm, save_path, 1, [0.0] * 3, [0.0] * 3, 0, 0.2)
            algorithm.server_model.weight.data.zero_()
            resumed = load_resume(algorithm, save_path)

        self.assertEqual(resumed['start_iter'], 1)
        self.assertEqual(algorithm.server_model.weight.item(), 6.0)


if __name__ == '__main__':
    unittest.main()
