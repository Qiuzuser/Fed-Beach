"""FedOMG source numerical fidelity, persistent SGD, scope and benchmark protocol."""
import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedomg_sam import FedOMGLateFTSAM, omg_direction
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_fedsav2 import assert_nested
from tests.test_sam_lateft import small_segmenter
from tests.test_sam_main import read_jsonl, run
from tools.sam.summarize_sam import METHOD_ORDER

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'archive/reference/SAM/code/Selective/FedOMG/FedOMG-DG/algorithms/FedOMG/utils/fed_merge.py'


def reference_functions():
    tree = ast.parse(SOURCE.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('OMG', 'FedOMG')]
    namespace = {'torch': torch, 'np': np, 'vector_to_parameters': torch.nn.utils.vector_to_parameters,
                 'ParamDict': OrderedDict}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['OMG'], namespace['FedOMG']


def make_method(*extra, sizes=None):
    args = _legacy_args(['--alg', 'fedomg_sam', '--device', 'cpu', *extra])
    with patch.object(FedOMGLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
        return FedOMGLateFTSAM(args, sizes or {0: 2, 2: 4, 3: 6})


def run_fedomg(save_path, *extra):
    with patch.object(FedOMGLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
        return run(save_path, '--alg', 'fedomg_sam', *extra)


class OMGSourceTests(unittest.TestCase):
    def test_solver_matches_unmodified_source_and_detaches_updates(self):
        source, _ = reference_functions()
        torch.manual_seed(1)
        cases = [torch.randn(3, 101), torch.tensor([[1., -2., 4.], [-1., 2., -4.], [.1, .1, .1]]),
                 torch.zeros(3, 17), torch.randn(2, 31), torch.randn(1, 7), torch.randn(50, 7)]
        for rows in cases:
            for radius in (0., .5, 1.):
                with self.subTest(shape=rows.shape, radius=radius):
                    expected = source(rows, rows.shape[0], radius).detach()
                    before = rows.clone()
                    rows.requires_grad_(True)
                    with torch.no_grad():
                        actual, details = omg_direction(rows, radius)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(rows.detach(), before, rtol=0, atol=0)
                    self.assertIsNone(rows.grad)
                    self.assertFalse(actual.requires_grad)
                    self.assertAlmostEqual(sum(details['simplex_weights']), 1., places=6)
                    self.assertLessEqual(details['objective_best'], details['objective_initial'])
                    self.assertEqual((details['solver_steps'], details['objective_evaluations']), (20, 21))
                    rows.requires_grad_(False)

    def test_zero_radius_retains_source_weighted_row_normalization(self):
        rows = torch.tensor([[1., 2.], [4., 8.], [-2., -3.]])
        sample_weights = torch.tensor([.2, .3, .5])
        actual, _ = omg_direction(rows * sample_weights[:, None], 0.)
        # The source multiplies each row by 1/M before summation (FP32 rounding).
        torch.testing.assert_close(actual, (rows * sample_weights[:, None]).sum(0) / 3, rtol=2e-7, atol=2e-8)
        self.assertFalse(torch.allclose(actual, (rows * sample_weights[:, None]).sum(0)))
        zero, _ = omg_direction(torch.zeros(3, 8), .5)
        self.assertEqual(int(torch.count_nonzero(zero)), 0)

    def test_server_matches_original_wrapper_and_broadcast(self):
        _, wrapper = reference_functions()
        torch.manual_seed(3)
        method = make_method()
        original_global = copy.deepcopy(method.model).requires_grad_(False)
        frozen = {n: p.detach().clone() for n, p in method.model.named_parameters() if not p.requires_grad}
        clients = {}
        for c in method.client_weights:
            client = copy.deepcopy(original_global)
            update = {n: v + torch.randn_like(v) * (.01 + c * .03) for n, v in method.global_state.items()}
            with torch.no_grad():
                for n, p in client.named_parameters():
                    if n in update:
                        p.copy_(update[n])
            clients[c] = client
            method.collect_update(c, update)
        expected = wrapper(clients, method.client_weights, original_global,
                           SimpleNamespace(train_domain_list=list(clients)), .5, .5)
        method.server_aggre()
        for name, value in method.global_state.items():
            torch.testing.assert_close(value, expected[name], rtol=1e-6, atol=1e-7)
        for name, p in method.model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(p.detach(), frozen[name], rtol=0, atol=0)
        self.assertEqual(method.completed_rounds, 1)
        self.assertFalse(method.has_private_params)
        self.assertIs(method.personal_model(0), method.global_model())
        payload = 4 * sum(v.numel() for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {c: (payload, payload) for c in clients})
        self.assertEqual(method.last_aggregation['clients'], [0, 2, 3])
        self.assertEqual(method.last_aggregation['sample_weights'], method.client_weights)

    def test_nonfinite_or_invalid_input_fails_before_broadcast(self):
        for rows, radius in ((torch.ones(3, 2), -1.), (torch.ones(3, 2), float('nan')),
                             (torch.empty(0, 2), .5), (torch.ones(3, 2, dtype=torch.float64), .5)):
            with self.assertRaises(ValueError):
                omg_direction(rows, radius)
        with self.assertRaises(FloatingPointError):
            omg_direction(torch.full((3, 2), float('inf')), .5)
        method = make_method()
        original = copy.deepcopy(method.global_state)
        bad = copy.deepcopy(original)
        bad['head.bias'][0] = float('nan')
        with self.assertRaises(FloatingPointError):
            method.collect_update(0, bad)
        with self.assertRaises(ValueError):
            method.collect_update(1, original)  # Unseen client.
        method.collect_update(0, original)
        with self.assertRaises(ValueError):
            method.collect_update(0, original)
        with self.assertRaises(RuntimeError):
            method.server_aggre()
        with self.assertRaises(RuntimeError):
            method.state_dict()
        assert_nested(self, original, method.global_state)


class FedOMGTrainingTests(unittest.TestCase):
    def test_persistent_sgd_and_steplr_match_independent_clients(self):
        torch.manual_seed(7)
        method = make_method('--iters', '4')  # StepLR at epoch 3; round 4 uses the decayed lr.
        models = {c: copy.deepcopy(method.model) for c in method.client_weights}
        opts = {c: torch.optim.SGD([p for p in m.parameters() if p.requires_grad],
                                  lr=.001, momentum=.9, weight_decay=5e-4) for c, m in models.items()}
        schedulers = {c: torch.optim.lr_scheduler.StepLR(o, step_size=3, gamma=.1) for c, o in opts.items()}
        loaders = {c: DataLoader(tiny_dataset(n, c), batch_size=2) for c, n in ((0, 2), (2, 4), (3, 6))}
        source, _ = reference_functions()
        for r in range(4):
            old_global = copy.deepcopy(method.global_state)
            rows = []
            for c, model in models.items():
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if p.requires_grad:
                            p.copy_(old_global[n])
                expected_lr = opts[c].param_groups[0]['lr']
                for x, y in loaders[c]:
                    opts[c].zero_grad(set_to_none=True)
                    F.binary_cross_entropy_with_logits(model(x), y).backward()
                    opts[c].step()
                schedulers[c].step()
                update = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
                rows.append(torch.cat([((update[n] - v) * method.client_weights[c]).flatten()
                                       for n, v in old_global.items()]))
                method.client_train(c, loaders[c], r)
                self.assertEqual(method.last_components[c]['lr'], expected_lr)
                assert_nested(self, method.optimizer_states[c], opts[c].state_dict())
                assert_nested(self, method.scheduler_states[c], schedulers[c].state_dict())
            direction = source(torch.stack(rows), 3, .5).detach()
            expected = torch.cat([v.flatten() for v in old_global.values()]) + .5 * direction
            method.server_aggre()
            torch.testing.assert_close(torch.cat([v.flatten() for v in method.global_state.values()]),
                                       expected, rtol=0, atol=0)
        self.assertEqual(method.last_components[0]['lr'], .0001)
        saved = copy.deepcopy(method.state_dict())
        method.load_state_dict(saved)
        assert_nested(self, method.state_dict(), saved)

    def test_actual_sam_zero_prompts_and_only_late_blocks_are_updated(self):
        args = _legacy_args(['--alg', 'fedomg_sam', '--device', 'cpu'])
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: small_segmenter()):
            method = FedOMGLateFTSAM(args, {0: 4})
        before = {n: p.detach().clone() for n, p in method.model.named_parameters()}
        images, labels = torch.rand(4, 3, 64, 64), torch.randint(0, 2, (4, 2, 16, 16)).float()
        with patch.object(method.model.prompt_encoder, 'forward', wraps=method.model.prompt_encoder.forward) as prompt:
            method.client_train(0, [(images, labels)], 0)
            prompt.assert_called_once_with(points=None, boxes=None, masks=None)
        method.server_aggre()
        changed = []
        for name, p in method.model.named_parameters():
            self.assertEqual(p.dtype, torch.float32)
            if not p.requires_grad:
                torch.testing.assert_close(p.detach(), before[name], rtol=0, atol=0)
            elif not torch.equal(p.detach(), before[name]):
                changed.append(name)
        self.assertEqual({int(n.split('.')[2]) for n in changed if n.startswith('image_encoder.')}, set(range(6, 12)))
        self.assertTrue(any(n.startswith('mask_decoder.') for n in changed))
        self.assertTrue(any(n.startswith('head.') for n in changed))

    def test_checkpoint_validates_scope_clients_and_schedules(self):
        method = make_method()
        for c in method.client_weights:
            method.client_train(c, DataLoader(tiny_dataset(2, c), batch_size=2), 0)
        method.server_aggre()
        saved = copy.deepcopy(method.state_dict())
        with self.assertRaises(ValueError):
            make_method('--omg_c', '.1').load_state_dict(saved)
        for key in ('optimizer_states', 'scheduler_states'):
            bad = copy.deepcopy(saved)
            del bad[key][0]
            with self.assertRaisesRegex(ValueError, 'optimizer/scheduler'):
                method.load_state_dict(bad)
        bad = copy.deepcopy(saved)
        bad['scheduler_states'][0]['last_epoch'] = 100
        with self.assertRaisesRegex(ValueError, 'scheduler'):
            method.load_state_dict(bad)
        bad = copy.deepcopy(saved)
        bad['global_state']['prompt_encoder.weight'] = torch.zeros(2, 2)
        with self.assertRaisesRegex(ValueError, 'out-of-scope'):
            method.load_state_dict(bad)
        with self.assertRaisesRegex(ValueError, 'round'):
            method.client_train(0, [], 0)
        method.load_state_dict(saved)
        method.global_state['head.bias'].add_(1.)
        self.assertFalse(torch.equal(saved['global_state']['head.bias'], method.global_state['head.bias']))

    def test_recipe_fingerprint_launcher_and_summary(self):
        args = _legacy_args(['--alg', 'fedomg_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.omg_momentum, args.omg_global_lr, args.omg_c,
                          args.omg_lr_decay_at, args.omg_lr_gamma, args.lateft_last_k),
                         (.001, .0005, .9, .5, .5, .8, .1, 6))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedomg_sam')
        for key, value in (('omg_global_lr', '.05'), ('omg_c', '.4'), ('omg_momentum', '.5'),
                           ('omg_lr_decay_at', '.5'), ('omg_lr_gamma', '.2'), ('lateft_last_k', '3')):
            changed = _legacy_args(['--alg', 'fedomg_sam', '--' + key, value])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 3), main_sam.experiment_fingerprint(changed, 3))
        original = _legacy_args(['--alg', 'fedavglateft_sam'])
        unused = _legacy_args(['--alg', 'fedavglateft_sam', '--omg_c', '.9'])
        self.assertEqual(main_sam.experiment_fingerprint(original, 3), main_sam.experiment_fingerprint(unused, 3))
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        out = subprocess.run(['bash', 'run_sam_benchmark.sh', '4,5,6,7', 'fedomg_sam', 'all'],
                             cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
        plans = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([p['fold'] for p in plans], list(range(7)))
        for plan in plans:
            cmd = ' '.join(plan['command'])
            for flag in ('--lr 1e-3', '--weight_decay 5e-4', '--lateft_last_k 6', '--omg_global_lr 0.5',
                         '--omg_c 0.5', '--omg_momentum 0.9', '--batch 4', '--eval_every 1', '--patience 40',
                         '--min_train_rounds 50', '--omg_lr_decay_at 0.8', '--omg_lr_gamma 0.1'):
                self.assertIn(flag, cmd)
        self.assertNotIn('fedomg_sam', dict(METHOD_ORDER))

    def test_strict_best_at_minimum_fifty_rounds_and_server_log(self):
        evaluations = []

        def evaluate(method, *unused):
            i = len(evaluations)
            x = [.5, .5004][i] if i < 2 else .49 - .01 * i
            g, u = .2 + .01 * i, .9 - .02 * i
            metrics = {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': g, 'A_P': g, 'A_U': u,
                       'O_bar': (2 * g + u) / 3,
                       'details': {k: {} for k in ('G_val', 'P_val', 'G_test', 'P_test', 'U')}}
            evaluations.append(metrics)
            return metrics

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', evaluate):
            prefix, result = run_fedomg(tmp)
            self.assertEqual((result['best_round'], result['stopped_round']), (10, 50))
            self.assertEqual(len(evaluations), 10)
            for key in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar'):
                self.assertEqual(result[key], evaluations[1][key])
            best = torch.load(prefix + '.pth', weights_only=False)
            last = torch.load(prefix + '_last.pth', weights_only=False)
            self.assertEqual((best['method']['completed_rounds'], last['method']['completed_rounds']), (10, 50))
            self.assertEqual(last['method']['scheduler_states'][0]['last_epoch'], 50)
            rounds = read_jsonl(prefix + '_rounds.jsonl')
            self.assertEqual([r['aggregation']['round'] for r in rounds], list(range(1, 51)))
            self.assertEqual(rounds[0]['aggregation']['objective_evaluations'], 21)

    def test_resume_restores_sgd_schedules_server_state_and_best(self):
        common = ['--iters', '7', '--eval_every', '2', '--checkpoint_every', '3', '--patience', '0']
        original = FedOMGLateFTSAM.client_train

        def crash(self, client, loader, round_idx):
            if round_idx == 4:
                raise RuntimeError('simulated crash')
            return original(self, client, loader, round_idx)

        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run_fedomg(os.path.join(tmp, 'full'), *common)
            with patch.object(FedOMGLateFTSAM, 'client_train', crash), self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                run_fedomg(os.path.join(tmp, 'crash'), *common)
            resumed_prefix, resumed = run_fedomg(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(full, resumed)
            a_rows, b_rows = [read_jsonl(p + '_rounds.jsonl') for p in (full_prefix, resumed_prefix)]
            for a, b in zip(a_rows, b_rows):
                a.pop('seconds'); b.pop('seconds')
                a['aggregation'].pop('seconds'); b['aggregation'].pop('seconds')
                self.assertEqual(a, b)
            self.assertEqual(read_jsonl(full_prefix + '_evals.jsonl'), read_jsonl(resumed_prefix + '_evals.jsonl'))
            for suffix in ('.pth', '_last.pth'):
                a = torch.load(full_prefix + suffix, weights_only=False)
                b = torch.load(resumed_prefix + suffix, weights_only=False)
                assert_nested(self, a['method'], b['method'])



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
