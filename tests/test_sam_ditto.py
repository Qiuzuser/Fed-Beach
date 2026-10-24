"""Ditto's mathematical update, private-state boundaries and SAM integration."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.ditto_sam import DittoAdapterSAM, ditto_proximal_loss
from tests.test_sam_feddgga import assert_nested
from tests.test_sam_unified_adapter import arguments, dataset, tiny_model, fake_loaders, without_timing
from util.sam.efficiency import SAMEfficiencyTracker
from util.sam.protocol import training_metadata
from tools.sam.summarize_sam import collect, collect_progress, build_markdown


def method_for(sizes=None, coefficient=1.):
    args = arguments('ditto_sam', 'sam', '--ditto_lambda', str(coefficient))
    torch.manual_seed(31)
    with patch.object(DittoAdapterSAM, 'build_model', lambda self, a: tiny_model(a)):
        return DittoAdapterSAM(args, sizes or {0: 3, 1: 5})


def trainable(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


class DittoMathematicsTests(unittest.TestCase):
    def test_squared_L2_gradient_includes_half_and_detaches_center(self):
        p = torch.nn.Parameter(torch.tensor([1., 4., -2.]))
        q = torch.nn.Parameter(torch.tensor([[3., 5.]]))
        anchor = {'p': torch.tensor([2., 1., 0.], requires_grad=True),
                  'q': torch.tensor([[1., 2.]], requires_grad=True)}
        loss = ditto_proximal_loss({'p': p, 'q': q}, anchor, .7)
        self.assertAlmostEqual(float(loss.detach()), .7 / 2 * (1 + 9 + 4 + 4 + 9), places=5)
        loss.backward()
        torch.testing.assert_close(p.grad, .7 * (p.detach() - anchor['p'].detach()))
        torch.testing.assert_close(q.grad, .7 * (q.detach() - anchor['q'].detach()))
        self.assertTrue(all(t.grad is None for t in anchor.values()))

    def test_two_persistent_adam_branches_match_independent_reference_for_three_rounds(self):
        method = method_for(coefficient=.7)
        models = {branch: {c: copy.deepcopy(method.model) for c in (0, 1)}
                  for branch in ('upload', 'personal')}
        optimizers = {branch: {c: torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
                              for c, model in group.items()} for branch, group in models.items()}
        loaders = {c: DataLoader(dataset(n, 40+c), batch_size=2) for c, n in method.train_sizes.items()}
        initial_frozen = {n: p.clone() for n, p in method.model.named_parameters() if not p.requires_grad}
        tracker = SAMEfficiencyTracker(method.model, [0, 1], method.model.reference_params,
                                       client_parameter_copies=2, branch_activity=method.branch_activity)
        for r in range(3):
            center = copy.deepcopy(method.global_state)
            uploads = {}
            for c, loader in loaders.items():
                for branch in ('upload', 'personal'):
                    model, opt = models[branch][c], optimizers[branch][c]
                    if branch == 'upload':
                        with torch.no_grad():
                            for n, p in model.named_parameters():
                                if p.requires_grad:
                                    p.copy_(center[n])
                    for x, y in loader:
                        loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=torch.tensor(2.))
                        if branch == 'personal':
                            # Independent concatenated-vector oracle. Its center
                            # deliberately does not follow local upload updates.
                            vector = torch.cat([(p-center[n]).flatten() for n, p in model.named_parameters() if p.requires_grad])
                            loss = loss + .7 / 2 * torch.dot(vector, vector)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                uploads[c] = trainable(models['upload'][c])
                method.client_train(c, loader, r)
                assert_nested(self, method._trainable_state(), uploads[c])
                assert_nested(self, method.personal_states[c], trainable(models['personal'][c]))
                assert_nested(self, method.optimizer_states[c], optimizers['upload'][c].state_dict())
                assert_nested(self, method.personal_optimizer_states[c], optimizers['personal'][c].state_dict())
                assert_nested(self, method.global_state, center)
            private = copy.deepcopy(method.personal_states)
            moments = copy.deepcopy((method.optimizer_states, method.personal_optimizer_states))
            method.server_aggre()
            for n, value in method.global_state.items():
                torch.testing.assert_close(value, uploads[0][n] * (3/8) + uploads[1][n] * (5/8))
            method.global_model()
            for c in loaders:
                method.personal_model(c)
            assert_nested(self, method.personal_states, private)
            assert_nested(self, (method.optimizer_states, method.personal_optimizer_states), moments)
            tracker.complete_round(method.communication_payloads())
        self.assertEqual(method.branch_steps, {0: {'upload': 6, 'personal': 6}, 1: {'upload': 9, 'personal': 9}})
        for n, p in method.model.named_parameters():
            if n in initial_frozen:
                torch.testing.assert_close(p, initial_frozen[n], rtol=0, atol=0)
                self.assertIsNone(p.grad)
        single = sum(p.numel() for p in method.global_state.values())
        eff = tracker.snapshot()
        self.assertEqual(eff['trainable_params'], 2 * single)
        self.assertEqual(eff['parameter_breakdown']['private_parameters_per_client'], single)
        self.assertEqual(eff['comm_bytes'], 3 * 2 * 2 * single * 4)
        self.assertEqual(eff['evaluation_upload_bytes'], 0)
        self.assertNotIn('server_steps', eff)
        self.assertEqual(eff['branch_training'][0]['images'], {'upload': 9, 'personal': 9})

    def test_private_parameters_cannot_change_global_updates(self):
        normal, perturbed = method_for(), method_for()
        for values in perturbed.personal_states.values():
            for tensor in values.values():
                tensor.add_(3.)
        for method in (normal, perturbed):
            for c, n in method.train_sizes.items():
                method.client_train(c, DataLoader(dataset(n, 20+c), batch_size=2), 0)
            method.server_aggre()
        assert_nested(self, normal.global_state, perturbed.global_state)
        self.assertTrue(any(not torch.equal(normal.personal_states[0][n], v)
                            for n, v in perturbed.personal_states[0].items()))

    def test_round_boundary_and_checkpoint_contract_reject_invalid_states(self):
        method = method_for()
        with self.assertRaisesRegex(RuntimeError, 'every visible'):
            method.server_aggre()
        loader = DataLoader(dataset(3, 2), batch_size=2)
        method.client_train(0, loader, 0)
        with self.assertRaisesRegex(RuntimeError, 'completed aggregation'):
            method.state_dict()
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            method.client_train(0, loader, 0)
        method.client_train(1, DataLoader(dataset(5, 3), batch_size=2), 0)
        method.server_aggre()
        state = copy.deepcopy(method.state_dict())
        restored = method_for()
        restored.load_state_dict(state)
        assert_nested(self, restored.state_dict(), state)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            method_for(coefficient=.1).load_state_dict(state)
        broken = copy.deepcopy(state)
        broken['personal_optimizer_states'].pop(1)
        with self.assertRaisesRegex(ValueError, 'branch optimizer'):
            restored.load_state_dict(broken)
        broken = copy.deepcopy(state)
        broken['branch_steps'][0]['personal'] += 1
        with self.assertRaisesRegex(ValueError, 'moments/steps'):
            restored.load_state_dict(broken)


class DittoEntryTests(unittest.TestCase):
    def test_resume_from_complete_best_when_periodic_last_is_not_yet_written(self):
        def run(path, resume=False, interrupt=False):
            args = arguments('ditto_sam', 'sam', '--save_path', str(path), '--iters', '4',
                             '--checkpoint_every', '10', '--patience', '0')
            args.resume = resume
            original = DittoAdapterSAM.client_train
            def train(self, client, loader, round_idx):
                if interrupt and round_idx == 2:
                    raise RuntimeError('planned interruption before periodic checkpoint')
                return original(self, client, loader, round_idx)
            def scores(method, *unused):
                x = .4 + .01 * method.completed_rounds
                return {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': .2, 'A_P': .3,
                        'A_U': .4, 'O_bar': .3, 'details': {}}
            def identify(a):
                a.checkpoint_sha256 = 'fixture'
            with patch.object(DittoAdapterSAM, 'build_model', lambda self, a: tiny_model(a)), \
                 patch.object(DittoAdapterSAM, 'client_train', train), \
                 patch('main_sam.get_nuclei_loaders', fake_loaders), \
                 patch('main_sam.identify_checkpoint', identify), \
                 patch('main_sam.evaluate_round', scores), contextlib.redirect_stdout(io.StringIO()):
                main_sam.run_single_experiment(args, 6)
        with tempfile.TemporaryDirectory() as temporary:
            full, resumed = Path(temporary)/'full', Path(temporary)/'resumed'
            run(full)
            with self.assertRaisesRegex(RuntimeError, 'planned interruption'):
                run(resumed, interrupt=True)
            prefix = resumed/'ditto_sam_unseen6_seed0'
            self.assertFalse(Path(str(prefix)+'_last.pth').exists())
            best = torch.load(str(prefix)+'.pth', weights_only=False)
            self.assertEqual(best['round'], 2)
            self.assertTrue({'rng', 'selection', 'efficiency'} <= set(best))
            run(resumed, resume=True)
            a = torch.load(full/'ditto_sam_unseen6_seed0_last.pth', weights_only=False)
            b = torch.load(resumed/'ditto_sam_unseen6_seed0_last.pth', weights_only=False)
            assert_nested(self, without_timing(a['method']), without_timing(b['method']))
            self.assertEqual(a['selection']['best']['round'], b['selection']['best']['round'])
            assert_nested(self, a['rng']['train_loaders'], b['rng']['train_loaders'])

    def test_defaults_and_retired_cli(self):
        args = arguments('ditto_sam')
        info = training_metadata(args)
        self.assertEqual(args.ditto_lambda, 1.)
        self.assertEqual(info['selection_metric'], 'P_val')
        self.assertEqual(info['adapter']['aggregation'], 'sample_weighted_upload_branches')
        self.assertFalse(info['adapter']['server_distillation'])
        self.assertFalse(info['adapter']['additional_datasets'])
        for options in (['--ditto_lambda', '-1'], ['--ditto_lambda', 'nan'], ['--selection_policy', 'balanced']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                arguments('ditto_sam', 'sam', *options)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main_sam.parse_args(['--alg', 'perada_sam'])

    def test_P_validation_controls_best_round_and_summary_contains_branch_costs(self):
        def scores(method, *unused):
            r = method.completed_rounds
            g, p = {1: (.9, .5), 2: (.2, .5004), 3: (.1, .5008), 4: (.95, .4), 5: (.99, .4)}[r]
            return {'G_val': g, 'P_val': p, 'X_val': (g+p)/2,
                    'A_G': r/10, 'A_P': .7, 'A_U': .6, 'O_bar': (r/10+.7+.6)/3, 'details': {}}
        with tempfile.TemporaryDirectory() as temporary:
            args = arguments('ditto_sam', 'sam', '--save_path', temporary, '--iters', '10',
                             '--min_train_rounds', '5', '--patience', '3', '--checkpoint_every', '2')
            def identify(a):
                a.checkpoint_sha256 = 'test'
            with patch.object(DittoAdapterSAM, 'build_model', lambda self, a: tiny_model(a)), \
                 patch('main_sam.get_nuclei_loaders', fake_loaders), \
                 patch('main_sam.identify_checkpoint', identify), \
                 patch('main_sam.evaluate_round', scores), contextlib.redirect_stdout(io.StringIO()):
                main_sam.run_single_experiment(args, 6)
            prefix = Path(temporary) / 'ditto_sam_unseen6_seed0'
            result = json.loads(Path(str(prefix)+'_result.json').read_text())
            self.assertEqual((result['best_round'], result['stopped_round']), (3, 5))
            self.assertEqual(result['selection_score'], .5008)
            self.assertEqual(result['A_G'], .3)
            state = torch.load(str(prefix)+'_last.pth', weights_only=False)
            self.assertNotIn(6, state['method']['personal_states'])
            self.assertEqual(set(state['rng']['train_loaders']), set(range(6)))
            text = build_markdown({'ditto_sam': {6: result}}, [], 'Ditto', 7)
            self.assertIn('Ditto客户端双分支成本', text)
            eff = result['efficiency_at_stop']
            self.assertEqual(eff['trainable_params'], 2 * eff['trainable_params_per_model'])
            for client in eff['branch_training'].values():
                self.assertEqual(client['steps'], {'upload': 5, 'personal': 5})
                self.assertEqual(client['images'], {'upload': 10, 'personal': 10})


if __name__ == '__main__':
    unittest.main()
