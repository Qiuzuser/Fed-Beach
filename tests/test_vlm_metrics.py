#!/usr/bin/env python3
"""CPU-only regression tests for VLM validation and efficiency metrics."""

import csv
import copy
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

if 'bitsandbytes' not in sys.modules:
    bitsandbytes = types.ModuleType('bitsandbytes')
    bitsandbytes.optim = types.SimpleNamespace(AdamW8bit=object)
    sys.modules['bitsandbytes'] = bitsandbytes

from alg.base_vlm import FedVLMBase
from alg.feddat_vlm import feddat_vlm
from alg.fedpeptao_vlm import fedpeptao_vlm
from alg.fedsalora_vlm import fedsalora_vlm
from alg.fedselect_vlm import fedselect_vlm
from main_vlm import _write_result
from util.evalandprint_vlm import evalandprint_vlm, load_vlm_resume, _fingerprint


class FakeAlgorithm:
    def __init__(self, args, server_scores=None, client_scores=None):
        self.args = args
        self.server_scores = server_scores or {}
        self.client_scores = client_scores or {}
        self.server_calls = []
        self.client_calls = []
        self.server_adapter = {'weight': torch.tensor([1.0])}
        self.client_adapters = [
            {'weight': torch.tensor([float(cid)])}
            for cid in range(args.n_clients)
        ]
        self.efficiency = {
            'upload_bytes': 100,
            'download_bytes': 200,
            'communication_bytes': 300,
            'client_peak_memory_bytes': [10, 20],
            'peak_memory_bytes': 20,
            'trainable_params': 5,
            'trainable_percentage': 5.0,
            'total_params': 100,
            'global_params': 3,
            'private_params': 2,
            'complete': True,
        }

    def server_eval(self, loader):
        self.server_calls.append(loader)
        return 0.0, self.server_scores[loader]

    def client_eval(self, cid, loader):
        self.client_calls.append((cid, loader))
        return 0.0, self.client_scores[(cid, loader)]

    def server_adapter_state(self):
        return copy.deepcopy(self.server_adapter)

    def client_adapter_state(self, cid):
        return copy.deepcopy(self.client_adapters[cid])

    def load_server_adapter(self, state):
        self.server_adapter = copy.deepcopy(state)

    def load_client_adapter(self, cid, state):
        self.client_adapters[cid] = copy.deepcopy(state)

    def efficiency_snapshot(self):
        return copy.deepcopy(self.efficiency)

    def load_efficiency_state_dict(self, state):
        if state is None:
            self.efficiency['complete'] = False
            return
        self.efficiency.update(copy.deepcopy(state))


class CountModel:
    def __init__(self, total):
        self.total = total

    def count_trainable_params(self):
        return 0, self.total


class VLMValidationTests(unittest.TestCase):
    def make_args(self, patience=2, min_delta=0.001, min_train_rounds=0):
        return SimpleNamespace(
            n_clients=2,
            min_delta=min_delta,
            patience=patience,
            min_train_rounds=min_train_rounds,
            unseen_data='unseen',
        )

    def test_full_macro_validation_and_improvement_only_test_eval(self):
        args = self.make_args(patience=1)
        server_scores = {
            'v0': 0.2,
            'v1': 0.6,
            't0': 0.4,
            't1': 0.8,
            'unseen': 0.3,
        }
        client_scores = {
            (0, 'v0'): 0.4,
            (1, 'v1'): 0.8,
            (0, 't0'): 0.5,
            (1, 't1'): 0.9,
        }
        alg = FakeAlgorithm(args, server_scores, client_scores)

        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'run.pth')
            result = evalandprint_vlm(
                args, alg, [None, None], ['v0', 'v1'], ['t0', 't1'],
                save_path, None, {0: 0.0, 1: 0.0}, 0, False, 0,
            )

            self.assertAlmostEqual(result[0], 0.5)
            self.assertFalse(result[-1])
            best = torch.load(save_path, map_location='cpu', weights_only=False)
            self.assertEqual(best['best_round'], 1)
            self.assertNotIn('best_epoch', best)
            self.assertEqual(best['round_index_base'], 1)
            self.assertAlmostEqual(best['G_val'], 0.4)
            self.assertAlmostEqual(best['P_val'], 0.6)
            self.assertAlmostEqual(best['X_val'], 0.5)
            self.assertEqual(best['efficiency']['upload_bytes'], 100)

            alg.efficiency.update({
                'upload_bytes': 900,
                'download_bytes': 800,
                'communication_bytes': 1700,
                'client_peak_memory_bytes': [30, 40],
                'peak_memory_bytes': 40,
            })
            alg.server_scores.update({'v0': 0.1, 'v1': 0.3})
            alg.client_scores.update({(0, 'v0'): 0.2, (1, 'v1'): 0.4})
            server_test_calls = len([
                loader for loader in alg.server_calls
                if loader in {'t0', 't1', 'unseen'}
            ])
            client_test_calls = len([
                loader for _, loader in alg.client_calls
                if loader in {'t0', 't1'}
            ])

            result = evalandprint_vlm(
                args, alg, [None, None], ['v0', 'v1'], ['t0', 't1'],
                save_path, result[0], result[1], 1, False, result[3],
            )
            self.assertTrue(result[-1])
            self.assertEqual(server_test_calls, len([
                loader for loader in alg.server_calls
                if loader in {'t0', 't1', 'unseen'}
            ]))
            self.assertEqual(client_test_calls, len([
                loader for _, loader in alg.client_calls
                if loader in {'t0', 't1'}
            ]))

            best = torch.load(save_path, map_location='cpu', weights_only=False)
            self.assertEqual(best['best_round'], 1)
            self.assertEqual(best['efficiency']['upload_bytes'], 100)
            last = torch.load(
                str(Path(tmp) / 'run_last.pth'),
                map_location='cpu',
                weights_only=False,
            )
            self.assertEqual(last['completed_round'], 2)
            self.assertNotIn('current_round', last)
            self.assertEqual(last['efficiency']['upload_bytes'], 900)
            self.assertEqual(last['efficiency']['peak_memory_bytes'], 40)

            with open(Path(tmp) / 'run_metrics.csv', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['round'], '1')
            self.assertEqual(rows[0]['trainable_params'], '5')
            self.assertEqual(rows[0]['peak_memory_C0_bytes'], '10')
            self.assertEqual(rows[1]['round'], '2')
            self.assertEqual(rows[1]['is_best'], '0')
            self.assertEqual(rows[1]['A_G'], '')
            self.assertEqual(rows[1]['peak_memory_C1_bytes'], '40')

    def test_first_zero_validation_is_checkpointed(self):
        args = self.make_args(patience=0)
        alg = FakeAlgorithm(
            args,
            {'v0': 0.0, 'v1': 0.0, 't0': 0.0, 't1': 0.0, 'unseen': 0.0},
            {(0, 'v0'): 0.0, (1, 'v1'): 0.0,
             (0, 't0'): 0.0, (1, 't1'): 0.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'zero.pth')
            result = evalandprint_vlm(
                args, alg, [None, None], ['v0', 'v1'], ['t0', 't1'],
                save_path, None, {0: 0.0, 1: 0.0}, 0, False, 0,
            )
            self.assertEqual(result[0], 0.0)
            self.assertTrue(Path(save_path).exists())
            checkpoint = torch.load(
                save_path, map_location='cpu', weights_only=False)
            self.assertEqual(checkpoint['best_round'], 1)
            self.assertEqual(checkpoint['X_val'], 0.0)

    def test_early_stopping_waits_for_minimum_training_rounds(self):
        args = self.make_args(patience=8, min_train_rounds=50)
        alg = FakeAlgorithm(
            args,
            {'v0': 0.0, 'v1': 0.0},
            {(0, 'v0'): 0.0, (1, 'v1'): 0.0},
        )
        alg.early_stop_ref = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'minimum.pth')
            result = evalandprint_vlm(
                args, alg, [None, None], ['v0', 'v1'], [None, None],
                save_path, 1.0, {0: 0.0, 1: 0.0}, 48, False, 7,
            )
            self.assertEqual(result[3], 8)
            self.assertFalse(result[-1])

            result = evalandprint_vlm(
                args, alg, [None, None], ['v0', 'v1'], [None, None],
                save_path, result[0], result[1], 49, False, result[3],
            )
            self.assertEqual(result[3], 9)
            self.assertTrue(result[-1])

    def test_resume_prefers_completed_round_and_rejects_legacy(self):
        args = self.make_args()
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'resume.pth')
            last_path = Path(tmp) / 'resume_last.pth'
            torch.save({
                'protocol_version': 3,
                'experiment_fingerprint': _fingerprint(args),
                'early_stop_ref': 0.6995,
                'server_adapter': {'weight': torch.tensor([2.0])},
                'client_adapters': [
                    {'weight': torch.tensor([3.0])},
                    {'weight': torch.tensor([4.0])},
                ],
                'completed_round': 3,
                'current_round': 99,
                'best_x_val': 0.7,
                'best_no_improve': 2,
                'best_tacc': {0: 0.4, 1: 0.5},
                'efficiency': {
                    'upload_bytes': 12,
                    'download_bytes': 34,
                    'client_peak_memory_bytes': [5, 6],
                    'complete': True,
                },
            }, last_path)
            alg = FakeAlgorithm(args)
            resumed = load_vlm_resume(alg, save_path)
            self.assertEqual(resumed['start_iter'], 3)
            self.assertEqual(resumed['best_val_mean'], 0.7)
            self.assertEqual(alg.efficiency['upload_bytes'], 12)

            torch.save({
                'current_round': 4,
                'best_val_mean': 0.25,
                'best_no_improve': 1,
            }, last_path)
            legacy_alg = FakeAlgorithm(args)
            with self.assertRaisesRegex(ValueError, 'incompatible VLM resume'):
                load_vlm_resume(legacy_alg, save_path)


class VLMEfficiencyTests(unittest.TestCase):
    @staticmethod
    def bare(cls):
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        return instance

    def test_tensor_bytes_counters_and_efficiency_snapshot(self):
        alg = self.bare(FedVLMBase)
        alg.args = SimpleNamespace(n_clients=2)
        alg.client_adapters = [{
            'float': torch.zeros(3, dtype=torch.float32),
            'long': torch.zeros(2, dtype=torch.int64),
        }]
        alg.server_adapter = {'half': torch.zeros(5, dtype=torch.float16)}
        alg.gpu_models = {0: CountModel(100)}
        alg._efficiency_lock = threading.Lock()
        alg._upload_bytes = 0
        alg._download_bytes = 0
        alg._client_peak_memory_bytes = [10, 20]
        alg._efficiency_complete = True

        self.assertEqual(alg.communication_upload_bytes(0), 28)
        self.assertEqual(alg.communication_download_bytes(0), 10)
        alg._record_upload(0)
        alg._record_download(0)
        snapshot = alg.efficiency_snapshot()
        self.assertEqual(snapshot['communication_bytes'], 38)
        self.assertEqual(snapshot['peak_memory_bytes'], 20)
        self.assertEqual(snapshot['trainable_params'], 5)
        self.assertEqual(snapshot['trainable_percentage'], 5.0)

    def test_peak_memory_tracks_largest_fullft_device(self):
        alg = self.bare(FedVLMBase)
        alg._mode = 'fullft'
        alg._efficiency_lock = threading.Lock()
        alg._client_peak_memory_bytes = [0, 0]

        with patch('alg.base_vlm.torch.cuda.device_count', return_value=3), \
                patch('alg.base_vlm.torch.cuda.synchronize') as synchronize, \
                patch('alg.base_vlm.torch.cuda.reset_peak_memory_stats') as reset, \
                patch('alg.base_vlm.torch.cuda.max_memory_allocated',
                      side_effect=lambda device: [100, 300, 200][device]):
            devices = alg._start_memory_tracking(0)
            alg._finish_memory_tracking(1, devices)

        self.assertEqual(devices, [0, 1, 2])
        self.assertEqual(alg._client_peak_memory_bytes, [0, 300])
        self.assertEqual(synchronize.call_count, 6)
        self.assertEqual(reset.call_count, 3)

        alg._mode = 'lora'
        self.assertEqual(alg._memory_devices(2), [2])

    def test_method_specific_parameter_and_communication_scopes(self):
        salora = self.bare(fedsalora_vlm)
        salora.client_adapters = [{
            'layer.lora_A.weight': torch.zeros(2, dtype=torch.float32),
            'layer.lora_B.weight': torch.zeros(3, dtype=torch.float16),
            'model.mm_projector.weight': torch.zeros(4, dtype=torch.float32),
        }]
        salora.server_adapter = copy.deepcopy(salora.client_adapters[0])
        self.assertEqual(salora.global_private_parameter_counts(), (6, 3))
        self.assertEqual(salora.communication_upload_bytes(0), 24)
        self.assertEqual(salora.communication_download_bytes(0), 24)

        dat = self.bare(feddat_vlm)
        dat.client_adapters = [{
            'layer.adapter_s.down.weight': torch.zeros(2, dtype=torch.float32),
            'layer.adapter_c.down.weight': torch.zeros(3, dtype=torch.float32),
            'model.mm_projector.weight': torch.zeros(4, dtype=torch.float16),
        }]
        dat.server_adapter = copy.deepcopy(dat.client_adapters[0])
        self.assertEqual(dat.global_private_parameter_counts(), (6, 3))
        self.assertEqual(dat.communication_upload_bytes(0), 16)
        self.assertEqual(dat.communication_download_bytes(0), 16)

        peptao = self.bare(fedpeptao_vlm)
        peptao._n_layers = 4
        peptao._prompt_layer_list = [0, 2]
        peptao.client_adapters = [{
            'prefix_encoder.embedding.weight': torch.zeros(
                16, dtype=torch.float32),
        }]
        peptao.server_adapter = copy.deepcopy(peptao.client_adapters[0])
        self.assertEqual(peptao.global_private_parameter_counts(), (8, 8))
        self.assertEqual(peptao.communication_upload_bytes(0), 64)
        self.assertEqual(peptao.communication_download_bytes(0), 32)

        select = self.bare(fedselect_vlm)
        select.client_masks = [{1}]
        select.client_adapters = [{
            'model.layers.1.weight': torch.zeros(3, dtype=torch.float32),
            'model.mm_projector.weight': torch.zeros(2, dtype=torch.float32),
        }]
        select.server_adapter = {
            'full': torch.zeros(20, dtype=torch.float16),
        }
        select.gpu_models = {0: CountModel(100)}
        metrics = select.parameter_metrics()
        self.assertEqual(metrics['trainable_params'], 5)
        self.assertEqual(metrics['global_params'], 5)
        self.assertEqual(metrics['private_params'], 0)
        self.assertEqual(select.communication_upload_bytes(0), 20)
        self.assertEqual(select.communication_download_bytes(0), 40)

    def test_feddat_restores_global_mode_after_eval_failure(self):
        class Model:
            def load_trainable_state_dict(self, state):
                self.state = state

        dat = self.bare(feddat_vlm)
        dat.n_gpus = 1
        dat.gpu_locks = {0: threading.Lock()}
        dat.gpu_models = {0: Model()}
        dat.client_adapters = [{'weight': torch.tensor([1.0])}]

        with patch('alg.feddat_vlm.eval_vlm', side_effect=RuntimeError('fail')):
            with self.assertRaisesRegex(RuntimeError, 'fail'):
                dat.client_eval(0, object())
        self.assertEqual(dat.gpu_models[0]._feddat_infer_mode, 'global')

    def test_result_text_contains_best_round_and_efficiency(self):
        args = SimpleNamespace(
            alg='fedavglora_vlm',
            model_name='model',
            batch=16,
            lora_r=8,
            wk_iters=0,
            iters=10,
            seed=0,
        )
        efficiency = {
            'trainable_params': 5_000_000,
            'trainable_percentage': 5.0,
            'total_params': 100_000_000,
            'global_params': 3_000_000,
            'private_params': 2_000_000,
            'upload_bytes': 1024,
            'download_bytes': 2048,
            'communication_bytes': 3072,
            'client_peak_memory_bytes': [4096, 8192],
            'peak_memory_bytes': 8192,
            'complete': True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            save_path = str(Path(tmp) / 'result.pth')
            _write_result(
                args, save_path, 0.1, 0.2, 0.3, 0.2, 7,
                efficiency, g_val=0.4, p_val=0.6, x_val=0.5,
            )
            text = Path(tmp, 'result_result.txt').read_text()
        self.assertIn('Best round: 7', text)
        self.assertIn('X_val     : 0.5000', text)
        self.assertIn('Params (global):           3.00M', text)
        self.assertIn('Comm. total:               3.00 KiB', text)
        self.assertIn('C1=8.00 KiB', text)


if __name__ == '__main__':
    unittest.main()
