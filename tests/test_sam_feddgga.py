"""FedDG-GA source parity, validation boundaries, SGD state and resume tests."""
import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.feddgga_sam import FedDGGASAM, adjust_ga_weights
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_main import fake_loaders, read_jsonl

SOURCE = Path(__file__).resolve().parents[1] / 'archive/reference/SAM/code/Adapter/FedDG-GA/utils/weight_adjust.py'


def make_method(*extra, sizes=None):
    args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'feddgga_sam', '--device', 'cpu', *extra])
    with patch.object(FedDGGASAM, 'build_model', lambda self, args: TinySegmenter()):
        return FedDGGASAM(args, sizes or {0: 2, 1: 4, 2: 6})


def trainable(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def assert_nested(test, a, b, exact=True):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0 if exact else 1e-5, atol=0 if exact else 1e-7)
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a:
            assert_nested(test, a[k], b[k], exact=exact)
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_nested(test, x, y, exact=exact)
    else:
        test.assertEqual(a, b)


def run(save_path, *extra):
    args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'feddgga_sam', '--device', 'cpu', '--num_workers', '0',
                                '--batch', '4', '--eval_batch', '4', '--save_path', save_path, *extra])
    with patch.object(FedDGGASAM, 'build_model', lambda self, a: TinySegmenter()), \
            patch('main_sam.get_nuclei_loaders', fake_loaders):
        main_sam.run_single_experiment(args, 3)
    prefix = os.path.join(save_path, 'feddgga_sam_unseen3_seed0')
    with open(prefix + '_result.json') as f:
        return prefix, json.load(f)


class GAWeightsTests(unittest.TestCase):
    def test_feedback_direction_next_round_normalization_and_zero_gaps(self):
        weights = {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
        before = {0: .8, 1: .7, 2: .6}
        after = {0: .6, 1: .8, 2: .6}
        actual = adjust_ga_weights(weights, before, after, .3)
        # Raw updates +.1, -.05, 0: global model lost Dice on client 0.
        expected = np.array([1 / 3 + .1, 1 / 3 - .05, 1 / 3])
        expected /= expected.sum()
        np.testing.assert_allclose(list(actual.values()), expected, rtol=0, atol=1e-15)
        self.assertEqual(weights, {0: 1 / 3, 1: 1 / 3, 2: 1 / 3})
        self.assertEqual(adjust_ga_weights(weights, before, before, .2), weights)
        self.assertEqual(adjust_ga_weights(weights, before, after, 0), weights)
        # Map by client identity even when score dictionaries have another order.
        self.assertEqual(adjust_ga_weights(weights, dict(reversed(list(before.items()))), after, .3), actual)

    @unittest.skipUnless(SOURCE.exists(), 'optional local reference repository is not available')
    def test_matches_released_source_including_noncentered_gaps_and_clipping(self):
        spec = importlib.util.spec_from_file_location('feddgga_source_weights', SOURCE)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        generator = np.random.default_rng(19)
        for _ in range(50):
            weights = dict(enumerate(generator.dirichlet(np.ones(3))))
            before = dict(enumerate(generator.random(3)))
            after = dict(enumerate(generator.random(3)))
            step = generator.uniform(.01, .5)
            expected = reference.refine_weight_dict_by_GA(
                weights.copy(), {c: {'acc': v} for c, v in before.items()},
                {c: {'acc': v} for c, v in after.items()}, step, 'acc')
            actual = adjust_ga_weights(weights, before, after, step)
            np.testing.assert_allclose(list(actual.values()), list(expected.values()), atol=1e-15)
        # All positive gaps would become zero if equal gaps were mean-centered;
        # the released code uses their absolute raw values instead.
        weights = {0: .8, 1: .1, 2: .1}
        actual = adjust_ga_weights(weights, {0: .1, 1: .1, 2: .1}, {0: .2, 1: .2, 2: .2}, .6)
        self.assertEqual(actual, {0: 1.0, 1: 0.0, 2: 0.0})

    def test_feedback_rejects_missing_clients_and_nonfinite_values(self):
        weights = {0: .5, 1: .5}
        with self.assertRaisesRegex(ValueError, 'visible'):
            adjust_ga_weights(weights, {0: .3}, {0: .4, 1: .4}, .2)
        with self.assertRaisesRegex(ValueError, 'finite'):
            adjust_ga_weights(weights, {0: .3, 1: .4}, {0: float('nan'), 1: .4}, .2)
        self.assertEqual(adjust_ga_weights(weights, {0: 0, 1: 0}, {0: 1, 1: 1}, 4), weights)


class GATrainingTests(unittest.TestCase):
    def test_defaults_fingerprint_and_required_feedback(self):
        args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'feddgga_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.ga_momentum, args.ga_step_size), (.001, .0005, .9, .2))
        self.assertEqual((args.ga_lr_decay_at, args.ga_lr_gamma), (.8, .1))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        for key in FedDGGASAM.fingerprint_keys:
            other = copy.copy(args)
            setattr(other, key, getattr(other, key) / 2)
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 3), main_sam.experiment_fingerprint(other, 3))
        method = make_method()
        with self.assertRaisesRegex(RuntimeError, 'local validation'):
            method.server_aggre()
        with self.assertRaisesRegex(RuntimeError, 'aggregation before'):
            method.adjust_aggregation_weights(0, {0: .3, 1: .3, 2: .3})

    def test_sgd_momentum_and_epoch_scheduler_match_independent_training_across_broadcast(self):
        torch.manual_seed(4)
        method = make_method('--iters', '5')
        models = {c: copy.deepcopy(method.model) for c in (0, 1, 2)}
        opts = {c: torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=.001,
                                   momentum=.9, weight_decay=.0005) for c, m in models.items()}
        schedulers = {c: torch.optim.lr_scheduler.StepLR(o, step_size=4, gamma=.1) for c, o in opts.items()}
        loaders = {c: DataLoader(tiny_dataset(n, seed=c + 12), batch_size=2)
                   for c, n in ((0, 2), (1, 4), (2, 6))}
        global_reference = trainable(method.model)
        weights = {c: 1 / 3 for c in models}
        for r in range(5):
            updates = {}
            for c, model in models.items():
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if p.requires_grad:
                            p.copy_(global_reference[n])
                for x, y in loaders[c]:
                    opts[c].zero_grad()
                    F.binary_cross_entropy_with_logits(model(x), y).backward()
                    opts[c].step()
                schedulers[c].step()
                updates[c] = trainable(model)
                method.client_train(c, loaders[c], r)
                # The independent aggregation sums pre-multiplied tensors;
                # production uses add_(alpha=weight), with FP32 rounding differences.
                assert_nested(self, trainable(method.model), updates[c], exact=False)
                assert_nested(self, method.optimizer_states[c], opts[c].state_dict(), exact=False)
                assert_nested(self, method.scheduler_states[c], schedulers[c].state_dict())
                self.assertTrue(all(v['momentum_buffer'].device.type == 'cpu'
                                    for v in method.optimizer_states[c]['state'].values()))
                method.observe_client_validation(c, [.8, .7, .6][c])
            global_reference = {n: sum(weights[c] * updates[c][n] for c in models) for n in global_reference}
            method.server_aggre()
            for n, value in global_reference.items():
                torch.testing.assert_close(method.global_state[n], value)
            state_before_adjustment = copy.deepcopy(method.global_state)
            stats = method.adjust_aggregation_weights(r, {0: .6, 1: .75, 2: .65})
            self.assertEqual(stats['weights_used'], weights)
            self.assertAlmostEqual(stats['step_size'], .2 - (r - 1) * .2 / 5)
            weights = stats['weights_next']
            assert_nested(self, method.global_state, state_before_adjustment)
            for c in models:
                assert_nested(self, trainable(method.personal_model(c)), method.global_state)
            self.assertAlmostEqual(method.last_components[0]['lr'], .001 if r < 4 else .0001)
        nbytes = sum(v.numel() * v.element_size() for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {c: (nbytes, nbytes) for c in models})
        self.assertFalse(method.has_private_params)


class GAIntegrationTests(unittest.TestCase):
    def test_every_round_feedback_uses_visible_validation_only_and_correct_models(self):
        loaders_by_id, calls = {}, []

        def loaders(args, unseen):
            result = fake_loaders(args, unseen)
            loaders_by_id.update({id(loader): c for c, loader in result[1].items()})
            return result

        def evaluate(model, loader, device, names):
            self.assertIn(id(loader), loaders_by_id)  # test/U cannot feed GA
            model.eval()
            state = torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])
            calls.append((loaders_by_id[id(loader)], state.clone()))
            return {'dice': [.8, .7, .6, .6, .75, .65][(len(calls) - 1) % 6]}

        def outer_eval(method, *args):
            return {'G_val': .5, 'P_val': .5, 'X_val': .5, 'A_G': .4, 'A_P': .4,
                    'A_U': .2, 'O_bar': 1 / 3, 'details': {}}

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(FedDGGASAM, 'build_model', lambda self, args: TinySegmenter()), \
                patch('main_sam.get_nuclei_loaders', loaders), patch('main_sam.evaluate', evaluate), \
                patch('main_sam.evaluate_round', outer_eval):
            args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'feddgga_sam', '--device', 'cpu', '--save_path', tmp,
                                       '--iters', '3', '--eval_every', '5', '--num_workers', '0'])
            main_sam.run_single_experiment(args, 3)
            self.assertEqual([c for c, _ in calls], [0, 1, 2, 0, 1, 2] * 3)
            for r in range(3):
                post = [calls[r * 6 + j][1] for j in (3, 4, 5)]
                self.assertTrue(torch.equal(post[0], post[1]) and torch.equal(post[1], post[2]))
                self.assertFalse(torch.equal(calls[r * 6][1], post[0]))
            prefix = os.path.join(tmp, 'feddgga_sam_unseen3_seed0')
            self.assertEqual([r['round'] for r in read_jsonl(prefix + '_evals.jsonl')], [3])
            records = read_jsonl(prefix + '_rounds.jsonl')
            self.assertTrue(all(r['aggregation_feedback']['validation_evaluations'] == 6 for r in records))
            self.assertGreater(records[1]['aggregation_feedback']['weights_used']['0'], 1 / 3)

    def test_resume_restores_ga_weights_momentum_scheduler_and_best_checkpoint(self):
        common = ['--iters', '7', '--eval_every', '2', '--checkpoint_every', '3', '--patience', '0']
        original = FedDGGASAM.adjust_aggregation_weights

        def crash(self, r, scores):
            result = original(self, r, scores)
            if r == 4:
                raise RuntimeError('GA crash after adjustment')
            return result

        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run(os.path.join(tmp, 'full'), *common)
            with patch.object(FedDGGASAM, 'adjust_aggregation_weights', crash), \
                    self.assertRaisesRegex(RuntimeError, 'GA crash'):
                run(os.path.join(tmp, 'crash'), *common)
            resumed_prefix, resumed = run(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(full, resumed)
            for suffix in ('.pth', '_last.pth'):
                a = torch.load(full_prefix + suffix, weights_only=False)
                b = torch.load(resumed_prefix + suffix, weights_only=False)
                assert_nested(self, a['method'], b['method'])
            rounds_a, rounds_b = (read_jsonl(p + '_rounds.jsonl') for p in (full_prefix, resumed_prefix))
            for a, b in zip(rounds_a, rounds_b):
                self.assertEqual(a['loss'], b['loss'])
                self.assertEqual(a['components'], b['components'])
                a['aggregation_feedback'].pop('seconds')
                b['aggregation_feedback'].pop('seconds')
                self.assertEqual(a['aggregation_feedback'], b['aggregation_feedback'])
            self.assertEqual(full['A_G'], full['A_P'])
            self.assertAlmostEqual(full['O_bar'], (full['A_G'] + full['A_P'] + full['A_U']) / 3)

    def test_strict_best_x_same_round_test_values_and_minimum_50(self):
        rounds, states = [], {}

        def evaluate(method, *args):
            r = 5 * (len(rounds) + 1)
            rounds.append(r)
            x = .5 + r / 100000 if r <= 15 else .4
            states[r] = copy.deepcopy(method.state_dict())
            return {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': r / 100, 'A_P': r / 100,
                    'A_U': .3, 'O_bar': (r / 50 + .3) / 3, 'details': {}}

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', evaluate):
            prefix, result = run(tmp, '--iters', '60')
            self.assertEqual(rounds, list(range(5, 51, 5)))
            self.assertEqual((result['best_round'], result['stopped_round']), (15, 50))
            self.assertEqual((result['A_G'], result['A_P'], result['A_U']), (.15, .15, .3))
            self.assertAlmostEqual(result['O_bar'], .2)
            best = torch.load(prefix + '.pth', weights_only=False)['method']
            assert_nested(self, best, states[15])



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
