"""FedCAC source comparisons, broadcast semantics, optimizer and checkpoint tests."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Tuple
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedcac_sam import FedCACLateFTSAM, critical_masks, collaboration_groups
from network.SAM.sam_selective import configure_late_ft
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_fedsav2 import assert_nested
from tests.test_sam_lateft import small_segmenter
from tests.test_sam_main import run, read_jsonl
from tools.sam.summarize_sam import METHOD_ORDER

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'archive/reference/SAM/code/Selective/Fling'


def source_method(relative, class_name, function):
    path = SOURCE / relative
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == function)
    scope = dict(globals())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope[function]


class Snapshot(nn.Module):
    """Expose only the trainable SAM subset to the unmodified source functions."""
    def __init__(self, state):
        super().__init__()
        self.values = nn.ParameterList([nn.Parameter(v.clone()) for v in state.values()])


def make_method(*extra, train_sizes=None):
    args = _legacy_args(['--alg', 'fedcac_sam', '--device', 'cpu', *extra])
    with patch.object(FedCACLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
        method = FedCACLateFTSAM(args, train_sizes or {0: 2, 2: 6, 3: 4})
    return method


def run_fedcac(save_path, *extra):
    with patch.object(FedCACLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
        return run(save_path, '--alg', 'fedcac_sam', *extra)


class FedCACSourceTests(unittest.TestCase):
    @unittest.skipUnless(SOURCE.is_dir(), 'local Fling reference unavailable')
    def test_masks_match_original_with_ties_small_tensors_and_zero_updates(self):
        source = source_method('fling/component/client/fedcac_client.py', 'FedCACClient', 'evaluate_critical_parameter')
        torch.manual_seed(4)
        before = {'weight': torch.randn(4, 7), 'bias': torch.tensor([1., 1., 1., 1.]),
                  'zero': torch.zeros(6), 'scalar': torch.ones(1),
                  'tiny': torch.zeros(4)}
        after = {k: v + .1 * torch.randn_like(v) for k, v in before.items()}
        after['bias'] = torch.tensor([2., 2., 3., 3.])
        after['zero'] = before['zero'].clone()
        after['tiny'] = torch.tensor([0., 1e-12, 1e-9, 1e-5])
        for tau in (0., .01, .4, .5, 1.):
            prev, updated = Snapshot(before), Snapshot(after)
            dummy = SimpleNamespace(model=updated, device='cpu')
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, expected = source(dummy, prev, updated, tau)
            actual = critical_masks(before, after, tau)
            for key, ref in zip(before, expected):
                self.assertEqual(actual[key].dtype, torch.bool)
                torch.testing.assert_close(actual[key], ref.bool(), rtol=0, atol=0)

    def test_time_varying_groups_directed_overlap_and_empty_masks(self):
        masks = {0: {'w': torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)},
                 2: {'w': torch.tensor([1, 0, 1, 0, 0, 0], dtype=torch.bool)},
                 3: {'w': torch.tensor([0, 0, 0, 1, 1, 0], dtype=torch.bool)}}
        groups, _ = collaboration_groups(masks, 1, 100)
        self.assertEqual(groups, {0: [0, 2], 2: [2, 0], 3: [3]})
        self.assertEqual(collaboration_groups(masks, 100, 100)[0], groups)
        self.assertEqual(collaboration_groups(masks, 101, 100)[0], {0: [0], 2: [2], 3: [3]})
        same = {c: masks[0] for c in masks}
        self.assertTrue(all(len(v) == 3 for v in collaboration_groups(same, 1000, 100)[0].values()))
        unequal = {0: {'w': torch.tensor([1, 0, 0, 0], dtype=torch.bool)},
                   2: {'w': torch.tensor([0, 1, 1, 1], dtype=torch.bool)}}
        _, details = collaboration_groups(unequal, 1, 100)
        self.assertEqual(details['overlap'][0][2], -1.)
        self.assertAlmostEqual(details['overlap'][2][0], 1 / 3, places=6)
        empty = {c: {'w': torch.zeros(4, dtype=torch.bool)} for c in masks}
        self.assertEqual(collaboration_groups(empty, 1, 100)[1]['threshold'], 0.)
        self.assertEqual(collaboration_groups({0: masks[0]}, 1, 100)[0], {0: [0]})

    @unittest.skipUnless(SOURCE.is_dir(), 'local Fling reference unavailable')
    def test_global_customized_and_broadcast_match_original_source(self):
        customized = source_method('fling/component/group/fedcac_group.py', 'FedCACServerGroup', 'get_customized_global_models')
        sync = source_method('fling/component/group/fedcac_group.py', 'FedCACServerGroup', 'sync')
        torch.manual_seed(9)
        method = make_method(train_sizes={0: 1, 2: 3, 3: 6})
        ids = list(method.client_weights)
        updates = {c: {n: v + .1 * (c + 1) * torch.randn_like(v) for n, v in method.global_state.items()}
                   for c in ids}
        for c in ids:
            method.collect_update(c, updates[c])
        expected_global = {n: sum(method.client_weights[c] * updates[c][n] for c in ids)
                           for n in method.global_state}
        clients = []
        for c in ids:
            local_masks = [v.int() for v in method._pending_masks[c].values()]
            model = Snapshot(updates[c])
            clients.append(SimpleNamespace(model=model, customized_model=copy.deepcopy(model),
                                           critical_parameter=torch.cat([v.flatten() for v in local_masks]),
                                           local_mask=local_masks, global_mask=[1 - v for v in local_masks]))
        group = SimpleNamespace(clients=clients, epoch=0,
                                args=SimpleNamespace(client=SimpleNamespace(client_num=3),
                                                     learn=SimpleNamespace(device='cpu', beta=100)),
                                server=SimpleNamespace(glob_dict=Snapshot(expected_global).state_dict()))
        customized(group)
        sync(group)
        method.server_aggre()
        for name, expected in expected_global.items():
            torch.testing.assert_close(method.global_state[name], expected, rtol=1e-6, atol=1e-7)
        for c, client in zip(ids, clients):
            for name, param in zip(method.global_state, client.model.parameters()):
                torch.testing.assert_close(method.personal_states[c][name], param.detach(), rtol=1e-6, atol=1e-7)
        self.assertEqual(method.completed_rounds, 1)


class FedCACTrainingTests(unittest.TestCase):
    def test_sgd_uses_post_broadcast_initialization_and_resets_momentum(self):
        torch.manual_seed(3)
        method = make_method()
        loaders = {c: DataLoader(tiny_dataset(n, c), batch_size=2)
                   for c, n in ((0, 2), (2, 6), (3, 4))}
        references = {c: copy.deepcopy(method.model) for c in loaders}
        for r in range(3):
            for c, loader in loaders.items():
                params = dict(references[c].named_parameters())
                with torch.no_grad():
                    for n, v in method.personal_states[c].items():
                        params[n].copy_(v)
                optimizer = torch.optim.SGD([p for p in params.values() if p.requires_grad],
                                            lr=.1, momentum=.9, weight_decay=0.)
                for x, y in loader:
                    optimizer.zero_grad(set_to_none=True)
                    nn.BCEWithLogitsLoss()(references[c](x), y).backward()
                    optimizer.step()
                method.client_train(c, loader, r)
                for name, actual in method._pending_states[c].items():
                    torch.testing.assert_close(actual, params[name].detach(), rtol=0, atol=0)
            method.server_aggre()
        self.assertNotIn('optimizer_states', method.state_dict())

    def test_real_sam_scope_and_masks_exclude_frozen_weights(self):
        args = _legacy_args(['--alg', 'fedcac_sam', '--device', 'cpu'])
        with patch.object(FedCACLateFTSAM, 'build_model', lambda self, args: configure_late_ft(small_segmenter())):
            method = FedCACLateFTSAM(args, {0: 4})
        before = {n: p.detach().clone() for n, p in method.model.named_parameters()}
        images, labels = torch.rand(4, 3, 64, 64), torch.randint(0, 2, (4, 2, 16, 16)).float()
        with patch.object(method.model.prompt_encoder, 'forward', wraps=method.model.prompt_encoder.forward) as prompt:
            method.client_train(0, [(images, labels)], 0)
            prompt.assert_called_once_with(points=None, boxes=None, masks=None)
        method.server_aggre()
        self.assertEqual(set(method.critical_masks[0]), set(method.global_state))
        for n, p in method.model.named_parameters():
            if not p.requires_grad:
                self.assertNotIn(n, method.critical_masks[0])
                torch.testing.assert_close(p.detach(), before[n], rtol=0, atol=0)
        self.assertEqual({int(n.split('.')[2]) for n in method.critical_masks[0] if n.startswith('image_encoder.')}, set(range(6, 12)))

    def test_evaluation_does_not_persist_client_or_global_values(self):
        method = make_method()
        for c in method.client_weights:
            method.collect_update(c, {n: v + (c + 1) * .1 * torch.randn_like(v)
                                      for n, v in method.global_state.items()})
        with self.assertRaisesRegex(RuntimeError, 'aggregation and broadcast'):
            method.personal_model(0)
        method.server_aggre()
        saved = copy.deepcopy(method.state_dict())
        for c in method.client_weights:
            actual = dict(method.personal_model(c).named_parameters())
            for n, expected in saved['personal_states'][c].items():
                torch.testing.assert_close(actual[n].detach(), expected, rtol=0, atol=0)
            actual = dict(method.global_model().named_parameters())
            for n, expected in saved['global_state'].items():
                torch.testing.assert_close(actual[n].detach(), expected, rtol=0, atol=0)
        assert_nested(self, method.state_dict(), saved)
        count = sum(v.numel() for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {c: (5 * count, 8 * count) for c in method.client_weights})

    def test_zero_critical_ratio_produces_fedavg_client_models(self):
        method = make_method('--fedcac_tau', '0')
        for c in method.client_weights:
            method.collect_update(c, {n: v + c + 1 for n, v in method.global_state.items()})
        method.server_aggre()
        for c, state in method.personal_states.items():
            for n in state:
                torch.testing.assert_close(state[n], method.global_state[n], rtol=0, atol=0)
                self.assertFalse(method.critical_masks[c][n].any())

    def test_checkpoint_scope_client_guards_and_complete_round(self):
        method = make_method()
        method.collect_update(0, copy.deepcopy(method.global_state))
        with self.assertRaisesRegex(RuntimeError, 'all visible'):
            method.server_aggre()
        with self.assertRaisesRegex(RuntimeError, 'completed aggregation'):
            method.state_dict()
        with self.assertRaises(ValueError):
            method.collect_update(1, copy.deepcopy(method.global_state))
        for c in (2, 3):
            method.collect_update(c, copy.deepcopy(method.global_state))
        method.server_aggre()
        state = copy.deepcopy(method.state_dict())
        fresh = make_method()
        fresh.load_state_dict(state)
        assert_nested(self, fresh.state_dict(), state)
        altered = make_method('--fedcac_beta', '170')
        with self.assertRaisesRegex(ValueError, 'collaboration settings'):
            altered.load_state_dict(state)
        state['critical_masks'][0].pop(next(iter(state['critical_masks'][0])))
        with self.assertRaisesRegex(ValueError, 'mask names'):
            fresh.load_state_dict(state)


class FedCACIntegrationTests(unittest.TestCase):
    def test_recipe_configuration_and_launcher(self):
        args = _legacy_args(['--alg', 'fedcac_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.lateft_last_k, args.fedcac_tau,
                          args.fedcac_beta, args.fedcac_momentum), (.1, 0., 6, .5, 100, .9))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedcac_sam')
        changed = _legacy_args(['--alg', 'fedcac_sam', '--fedcac_tau', '.4'])
        self.assertNotEqual(main_sam.experiment_fingerprint(args, 0), main_sam.experiment_fingerprint(changed, 0))
        a = _legacy_args(['--alg', 'fedavglateft_sam'])
        b = _legacy_args(['--alg', 'fedavglateft_sam', '--fedcac_beta', '170'])
        self.assertEqual(main_sam.experiment_fingerprint(a, 0), main_sam.experiment_fingerprint(b, 0))
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        out = subprocess.run(['bash', 'run_sam_benchmark.sh', '0,1,2,3', 'fedcac_sam', 'all'],
                             cwd=ROOT, env=env, check=True, capture_output=True, text=True).stdout
        plans = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([p['fold'] for p in plans], list(range(7)))
        for p in plans:
            cmd = ' '.join(p['command'])
            for flag in ('--lr 0.1', '--fedcac_momentum 0.9', '--fedcac_tau 0.5', '--fedcac_beta 100',
                         '--lateft_last_k 6', '--batch 4', '--min_train_rounds 50'):
                self.assertIn(flag, cmd)
        self.assertNotIn('fedcac_sam', dict(METHOD_ORDER))

    def test_best_X_records_distinct_G_P_U_with_minimum_50(self):
        calls, states = [], {}

        def evaluate(method, *unused):
            r = (len(calls) + 1) * 5
            x = .5 + r / 100000 if r <= 15 else .4
            states[r] = copy.deepcopy(method.state_dict())
            result = {'G_val': x - .05, 'P_val': x + .05, 'X_val': x,
                      'A_G': .3, 'A_P': .5 + r / 1000, 'A_U': .2,
                      'O_bar': (1. + r / 1000) / 3, 'details': {}}
            calls.append(result)
            return result

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', evaluate):
            prefix, result = run_fedcac(tmp)
            self.assertEqual((result['best_round'], result['stopped_round']), (15, 50))
            self.assertEqual(len(calls), 10)
            for key in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar'):
                self.assertEqual(result[key], calls[2][key])
            best = torch.load(prefix + '.pth', weights_only=False)
            assert_nested(self, best['method'], states[15])
            self.assertEqual(best['method']['completed_rounds'], 15)

    def test_resume_preserves_personal_models_masks_and_collaboration_round(self):
        common = ['--iters', '7', '--eval_every', '2', '--checkpoint_every', '3', '--patience', '0']
        original = FedCACLateFTSAM.client_train

        def crash(self, client, loader, r):
            if r == 4:
                raise RuntimeError('simulated crash')
            return original(self, client, loader, r)

        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run_fedcac(os.path.join(tmp, 'full'), *common)
            with patch.object(FedCACLateFTSAM, 'client_train', crash), self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                run_fedcac(os.path.join(tmp, 'crash'), *common)
            resumed_prefix, resumed = run_fedcac(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(full, resumed)
            self.assertEqual([x['components'] for x in read_jsonl(full_prefix + '_rounds.jsonl')],
                             [x['components'] for x in read_jsonl(resumed_prefix + '_rounds.jsonl')])
            for suffix in ('.pth', '_last.pth'):
                a = torch.load(full_prefix + suffix, weights_only=False)
                b = torch.load(resumed_prefix + suffix, weights_only=False)
                self.assertEqual(a['round'], b['round'])
                assert_nested(self, a['method'], b['method'])



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
