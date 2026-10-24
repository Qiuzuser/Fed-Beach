"""FedSAv2 optimizer parity, private-state isolation, head policy and two bests."""
import copy
import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedsalora_sam import FedSALoRASAM, is_private
from alg.SAM.fedsav2_sam import FedSAv2SAM
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_main import fake_loaders, read_jsonl
from util.sam.metrics import segmentation_loss


class TinyLoRASegmenter(TinySegmenter):
    def __init__(self):
        super().__init__()
        self.encoder.requires_grad_(False)
        self.adapter = nn.Module()
        self.adapter.lora_A = nn.Parameter(torch.randn(2, 3) * .1)
        self.adapter.lora_B = nn.Parameter(torch.zeros(4, 2))

    def forward(self, x):
        weight = self.encoder.weight + (self.adapter.lora_B @ self.adapter.lora_A)[:, :, None, None]
        return self.head(F.relu(F.conv2d(x, weight, self.encoder.bias)))


def make_method(*extra, head='mean'):
    args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'FedSAv2', '--device', 'cpu',
                                '--fedsa_global_head', head, *extra])
    with patch.object(FedSAv2SAM, 'build_model', lambda self, args: TinyLoRASegmenter()):
        return FedSAv2SAM(args, {0: 2, 1: 6})


def assert_nested(test, a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a:
            assert_nested(test, a[k], b[k])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_nested(test, x, y)
    else:
        test.assertEqual(a, b)


def run(save_path, *extra):
    args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'FedSAv2', '--device', 'cpu', '--num_workers', '0',
                                '--batch', '4', '--eval_batch', '4', '--save_path', save_path,
                                '--fedsa_global_head', 'mean', *extra])
    with patch.object(FedSAv2SAM, 'build_model', lambda self, args: TinyLoRASegmenter()), \
            patch('main_sam.get_nuclei_loaders', fake_loaders):
        main_sam.run_single_experiment(args, 3)
    prefix = os.path.join(save_path, 'FedSAv2_unseen3_seed0')
    with open(prefix + '_result.json') as f:
        return prefix, json.load(f)


class FedSAv2RecipeTests(unittest.TestCase):
    def test_recipe_identity_and_separate_output_fingerprint(self):
        self.assertEqual(_legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'FedSAv2']).fedsa_global_head, 'val_select')
        args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'FedSAv2', '--fedsa_global_head', 'mean'])
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/FedSAv2')
        self.assertEqual((args.lr, args.weight_decay, args.lora_dropout), (5e-4, .1, 0))
        self.assertEqual((args.warmup_ratio, args.max_grad_norm), (.06, 1))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        v1 = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'fedsalora_sam'])
        self.assertEqual((v1.lr, v1.weight_decay, v1.lora_dropout), (.02, 0, .05))
        self.assertNotEqual(main_sam.experiment_fingerprint(args, 3), main_sam.experiment_fingerprint(v1, 3))
        for field in FedSAv2SAM.fingerprint_keys:
            other = copy.copy(args)
            setattr(other, field, 'val_select' if field == 'fedsa_global_head'
                    else getattr(other, field) + .01)
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 3),
                                main_sam.experiment_fingerprint(other, 3), field)

    def test_local_updates_match_independent_adamw_schedule_and_clipping(self):
        torch.manual_seed(13)
        method = make_method('--iters', '4', '--max_grad_norm', '.01')
        loaders = {c: DataLoader(tiny_dataset(n, seed=c + 17), batch_size=2) for c, n in ((0, 2), (1, 6))}
        reference = copy.deepcopy(method.model)
        frozen = {n: p.detach().clone() for n, p in method.model.named_parameters() if not p.requires_grad}
        for round_idx in range(3):
            uploads = {}
            for c, loader in loaders.items():
                params = dict(reference.named_parameters())
                with torch.no_grad():
                    for name, value in {**method.global_state, **method.private_states[c]}.items():
                        params[name].copy_(value)
                optimizer = torch.optim.AdamW([
                    {'params': [p for n, p in reference.named_parameters() if p.requires_grad and not n.endswith('bias')], 'weight_decay': .1},
                    {'params': [p for n, p in reference.named_parameters() if p.requires_grad and n.endswith('bias')], 'weight_decay': 0},
                ], lr=5e-4, betas=(.9, .999), eps=1e-8)
                self.assertFalse(optimizer.state)
                for step, (x, y) in enumerate(loader):
                    optimizer.zero_grad()
                    segmentation_loss(reference(x), y).backward()
                    warmup = math.ceil(4 * len(loader) * .06)
                    position = round_idx * len(loader) + step
                    factor = position / warmup if position < warmup else (4 * len(loader) - position) / (4 * len(loader) - warmup)
                    for group in optimizer.param_groups:
                        group['lr'] = 5e-4 * factor
                    torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad], .01)
                    optimizer.step()
                expected = {n: p.detach().clone() for n, p in reference.named_parameters() if p.requires_grad}
                method.client_train(c, loader, round_idx)
                actual = {n: p.detach().clone() for n, p in method.model.named_parameters() if p.requires_grad}
                assert_nested(self, actual, expected)
                assert_nested(self, method.private_states[c], {n: v for n, v in expected.items() if is_private(n)})
                uploads[c] = expected
                self.assertFalse(method.make_optimizer().state)
            method.server_aggre()
            for n, value in method.global_state.items():
                self.assertIn('lora_A', n)
                torch.testing.assert_close(value, .25 * uploads[0][n] + .75 * uploads[1][n])
            for name, p in method.model.named_parameters():
                if name in frozen:
                    torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
                    self.assertIsNone(p.grad)

    def test_bias_group_and_warmup_clip_apply_to_all_trainable_parameters(self):
        method = make_method()
        optimizer = method.make_optimizer()
        groups = {id(p): g for g in optimizer.param_groups for p in g['params']}
        for name, p in method.model.named_parameters():
            if not p.requires_grad:
                self.assertNotIn(id(p), groups)
                continue
            self.assertEqual(groups[id(p)]['weight_decay'], 0 if name.endswith('bias') else .1)
            p.grad = torch.full_like(p, 100.)
        method.before_step(optimizer, 0, 0, 10)
        self.assertTrue(all(g['lr'] == 0 for g in optimizer.param_groups))
        self.assertLessEqual(torch.cat([p.grad.flatten() for p in method.model.parameters() if p.requires_grad]).norm(), 1.000001)
        method.before_step(optimizer, 12, 0, 10)
        self.assertTrue(all(g['lr'] == 5e-4 for g in optimizer.param_groups))


class FedSAv2EvaluationTests(unittest.TestCase):
    def test_global_and_personal_evaluation_never_persist_averaged_values(self):
        for policy in ('mean', 'val_select'):
            with self.subTest(policy=policy):
                method = make_method(head=policy)
                for c, state in method.private_states.items():
                    for value in state.values():
                        value.add_(c + .1)
                method.selected_global_head = 1 if policy == 'val_select' else None
                before = copy.deepcopy(method.state_dict())
                params = dict(method.model.named_parameters())
                for _ in range(2):
                    method.global_model()
                    assert_nested(self, method.state_dict(), before)
                    for name in before['private_states'][0]:
                        expected = ((before['private_states'][0][name] + before['private_states'][1][name]) / 2
                                    if policy == 'mean' or '.lora_B' in name
                                    else before['private_states'][1][name])
                        torch.testing.assert_close(params[name], expected)
                    for c in (0, 1):
                        method.personal_model(c)
                        for name, value in before['private_states'][c].items():
                            torch.testing.assert_close(params[name], value, rtol=0, atol=0)
                        assert_nested(self, method.state_dict(), before)
                method.load_state_dict(before)
                assert_nested(self, method.state_dict(), before)

    def test_head_selection_uses_only_visible_validation_and_one_head_for_G_U(self):
        method = make_method(head='val_select')
        for c in method.private_states:
            method.private_states[c]['head.bias'].fill_(c + 1)
        private = copy.deepcopy(method.private_states)
        val = {0: object(), 1: object()}
        calls = []

        def score(model, loader, device, names):
            self.assertIn(loader, val.values())
            value = float(model.head.bias[0].detach())
            calls.append(value)
            return {'dice': value / 3}

        with patch('alg.SAM.fedsav2_sam.evaluate', score):
            metadata = method.prepare_evaluation(val, 'cpu', ['OD', 'OC'])
        self.assertEqual(calls, [1., 1., 2., 2.])
        self.assertEqual(metadata['selected_head_client'], 1)
        method.global_model()
        torch.testing.assert_close(method.model.head.bias, private[1]['head.bias'])
        assert_nested(self, method.private_states, private)
        with self.assertRaisesRegex(ValueError, 'exactly the visible'):
            method.prepare_evaluation({0: object()}, 'cpu', ['OD', 'OC'])


class FedSAv2IntegrationTests(unittest.TestCase):
    def test_X_best_and_P_best_are_saved_independently_with_minimum_50(self):
        calls, states = [], {}

        def scripted(method, *args):
            r = 5 * (len(calls) + 1)
            calls.append(r)
            states[r] = copy.deepcopy(method.state_dict())
            x = .5 + r / 100000 if r <= 15 else .4
            p = .4 + r / 1000 if r <= 40 else .42
            return {'G_val': 2 * x - p, 'P_val': p, 'X_val': x, 'A_G': .3, 'A_P': r / 100,
                    'A_U': .2, 'O_bar': (.5 + r / 100) / 3, 'details': {}}

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', scripted):
            prefix, result = run(tmp, '--iters', '60')
            self.assertEqual(calls, list(range(5, 51, 5)))
            self.assertEqual((result['best_round'], result['stopped_round']), (15, 50))
            self.assertEqual(result['A_P'], .15)
            self.assertEqual(result['personal_best_diagnostic']['round'], 40)
            self.assertEqual(result['personal_best_diagnostic']['metrics']['A_P'], .4)
            best = torch.load(prefix + '.pth', weights_only=False)
            personal = torch.load(prefix + '_bestP.pth', weights_only=False)
            assert_nested(self, best['method'], states[15])
            assert_nested(self, personal['method'], states[40])

    def test_resume_restores_private_states_and_both_best_checkpoints(self):
        common = ['--iters', '7', '--eval_every', '2', '--checkpoint_every', '3', '--patience', '0']
        original = FedSAv2SAM.client_train

        def crash(self, c, loader, r):
            if r == 4:
                raise RuntimeError('simulated crash')
            return original(self, c, loader, r)

        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run(os.path.join(tmp, 'full'), *common)
            with patch.object(FedSAv2SAM, 'client_train', crash), self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                run(os.path.join(tmp, 'crash'), *common)
            resume_prefix, resumed = run(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(full, resumed)
            for suffix in ('.pth', '_bestP.pth', '_last.pth'):
                a = torch.load(full_prefix + suffix, weights_only=False)
                b = torch.load(resume_prefix + suffix, weights_only=False)
                self.assertEqual(a['round'], b['round'])
                assert_nested(self, a['method'], b['method'])
            # A stale auxiliary file must be restored from the completed last checkpoint.
            torch.save({'round': 999, 'method': {}}, resume_prefix + '_bestP.pth')
            _, again = run(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(again, resumed)
            self.assertNotEqual(torch.load(resume_prefix + '_bestP.pth', weights_only=False)['round'], 999)



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
