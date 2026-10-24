"""FedSPU neuron mapping, contributor aggregation, coordinate Adam and resume."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.fedspu_sam import FedSPUSAM
from network.SAM.sam_fedspu import SAMNeuronSelector, configure_fedspu
from network.SAM.sam_seg import SAMInputNormalization, SAMSegmenter
from tests.test_sam_fedsav2 import assert_nested
from tests.test_sam_lateft import small_segmenter
from tests.test_sam_main import read_jsonl
from util.sam.masked_adam import MaskedAdam
from util.sam.efficiency import SAMEfficiencyTracker
from util.sam.protocol import selection_metric
from tools.sam.summarize_sam import build_markdown

ROOT = Path(__file__).resolve().parents[1]


def small_model(args):
    model = small_segmenter()
    model.head = nn.Conv2d(4, 1, 1)
    model.input_normalizer = SAMInputNormalization(args.input_normalization)
    return model


def args_for(*extra):
    return main_sam.parse_args(['--dataset', 'nuclei', '--alg', 'fedspu_sam', '--device', 'cpu',
                                '--num_workers', '0', '--batch', '2', '--eval_batch', '2', *extra])


def method_for(*extra):
    torch.manual_seed(17)
    with patch('network.SAM.sam_seg.build_sam_segmenter', small_model):
        return FedSPUSAM(args_for(*extra), {0: 3, 1: 5})


def dataset(n, seed):
    g = torch.Generator().manual_seed(seed)
    return TensorDataset(torch.rand(n, 3, 64, 64, generator=g),
                         torch.randint(0, 2, (n, 1, 16, 16), generator=g).float())


def named_optimizer_states(method, client):
    opt = method.optimizer_states[client]
    return dict(zip(method.optimizer_param_names,
                    (opt['state'][index] for index in opt['param_groups'][0]['params'])))


class MaskedAdamTests(unittest.TestCase):
    def test_active_coordinates_match_independent_adam_and_inactive_are_bitwise_unchanged(self):
        torch.manual_seed(3)
        p = nn.Parameter(torch.randn(3, 4))
        refs = [nn.Parameter(v.clone()) for v in p.detach().flatten()]
        reference_opts = [torch.optim.Adam([v], lr=1e-4, betas=(.9, .999), eps=1e-8) for v in refs]
        selected = torch.zeros_like(p, dtype=torch.bool)
        opt = MaskedAdam([p], [selected])
        masks = [torch.rand_like(p) > .4 for _ in range(5)]
        masks[0].fill_(True)
        masks[1][:, :2] = False
        masks[2][:, :2] = True
        for step, mask in enumerate(masks):
            selected.copy_(mask)
            previous_p = p.detach().clone()
            previous = copy.deepcopy(opt.state.get(p, {}))
            grad = torch.randn_like(p)
            p.grad = grad.clone()
            opt.step()
            for j, (scalar, ref_opt) in enumerate(zip(refs, reference_opts)):
                scalar.grad = grad.flatten()[j].clone() if mask.flatten()[j] else None
                ref_opt.step()
            torch.testing.assert_close(p.flatten(), torch.stack(refs), rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(p[~mask], previous_p[~mask], rtol=0, atol=0)
            if previous:
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(opt.state[p][key][~mask], previous[key][~mask], rtol=0, atol=0)
            expected_steps = torch.stack(masks[:step+1]).sum(0)
            torch.testing.assert_close(opt.state[p]['step'], expected_steps, rtol=0, atol=0)
        # A normal scalar Adam counter cannot encode this asynchronous history.
        self.assertGreater(len(opt.state[p]['step'].unique()), 1)

    def test_serialized_coordinate_counters_restore_without_casting(self):
        p = nn.Parameter(torch.tensor([1., 2., 3.]))
        mask = torch.tensor([True, False, True])
        opt = MaskedAdam([p], [mask])
        p.grad = torch.tensor([1., 8., -2.])
        opt.step()
        state = copy.deepcopy(opt.state_dict())
        restored = MaskedAdam([nn.Parameter(p.detach().clone())], [mask])
        restored.load_state_dict(state)
        assert_nested(self, opt.state_dict(), restored.state_dict())
        loaded = next(iter(restored.state.values()))
        self.assertEqual(loaded['step'].dtype, torch.int64)
        self.assertEqual(loaded['exp_avg'].dtype, torch.float32)
        broken = copy.deepcopy(state)
        broken['state'][0]['step'] = torch.tensor(1.)
        with self.assertRaisesRegex(ValueError, 'coordinate layout'):
            restored.load_state_dict(broken)

    def test_dense_decoder_updates_and_empty_masks(self):
        p = nn.Parameter(torch.tensor([1., 2.]))
        q = nn.Parameter(p.detach().clone())
        frozen = nn.Parameter(torch.tensor([3., 4.]))
        opt = MaskedAdam([p, frozen], [None, torch.zeros_like(frozen, dtype=torch.bool)])
        reference = torch.optim.Adam([q], lr=1e-4)
        for _ in range(4):
            p.grad = q.grad = torch.tensor([.4, -.8])
            frozen.grad = torch.tensor([9., -9.])
            opt.step()
            reference.step()
        torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(frozen, torch.tensor([3., 4.]), rtol=0, atol=0)
        self.assertEqual(int(opt.state[frozen]['step'].sum()), 0)
        self.assertTrue((opt.state[p]['step'] == 4).all())


class NeuronSelectionTests(unittest.TestCase):
    def test_full_vit_b_scope_and_calibrated_scalar_budget(self):
        with torch.device('meta'):
            model = configure_fedspu(SAMSegmenter(None, num_classes=1))
        selector = SAMNeuronSelector(model)
        self.assertEqual((selector.candidate_count, selector.always_count), (85147136, 3925733))
        self.assertEqual(selector.active_count, 42568956)
        self.assertEqual(selector.active_count + selector.always_count, 46494689)
        self.assertLess(abs(selector.active_count / selector.candidate_count - .5), .0001)
        self.assertGreater(selector.rate, .7)
        for n, p in model.named_parameters():
            expected = n.startswith('image_encoder.blocks.') or n.startswith('head.') or (
                n.startswith('mask_decoder.') and not n.startswith('mask_decoder.iou_prediction_head.'))
            self.assertEqual(p.requires_grad, expected, n)
        selection = selector.sample(torch.Generator().manual_seed(5))
        selector.validate(selection)
        masks = selector.masks(selection)
        self.assertEqual(sum(int(m.sum()) for m in masks.values()), selector.active_count)
        self.assertEqual(set(masks), set(selector.shapes))
        self.assertTrue(all(tuple(m.shape) == selector.shapes[n] for n, m in masks.items()))

    def test_masks_follow_neuron_endpoints_and_preserve_complete_forward(self):
        torch.manual_seed(4)
        baseline = small_model(args_for()).eval()
        model = configure_fedspu(copy.deepcopy(baseline))
        selector = SAMNeuronSelector(model)
        chosen = selector.sample(torch.Generator().manual_seed(1))
        masks = selector.masks(chosen)
        d, heads = selector.dim, selector.info[0]['heads']
        r = torch.zeros(d, dtype=torch.bool)
        r[chosen['residual']] = True
        a = torch.zeros(d // heads, dtype=torch.bool)
        a[chosen['blocks'][0]['head']] = True
        expected = a.repeat(heads * 3)[:, None] & r[None, :]
        torch.testing.assert_close(masks['image_encoder.blocks.0.attn.qkv.weight'], expected)
        torch.testing.assert_close(masks['image_encoder.blocks.0.norm1.bias'], r)
        self.assertTrue(torch.equal(masks['image_encoder.blocks.0.attn.rel_pos_h'][0], a))
        self.assertFalse(any(n.startswith('mask_decoder') or 'patch_embed' in n or 'neck' in n for n in masks))
        images, _ = dataset(2, 10).tensors
        with torch.no_grad():
            torch.testing.assert_close(model(images), baseline(images), rtol=0, atol=0)
        self.assertEqual(list(model.state_dict()), list(baseline.state_dict()))


class FedSPUFederationTests(unittest.TestCase):
    def test_sparse_contributor_average_and_next_mask_broadcast(self):
        method = method_for()
        original = copy.deepcopy(method.global_state)
        trained_masks = {c: method.selector.masks(s) for c, s in method.masks.items()}
        local = {}
        for c in (0, 1):
            value = float(10 + c * 10)
            update = copy.deepcopy(method.global_state)
            for n in update:
                if n in trained_masks[c]:
                    update[n][trained_masks[c][n]] = value
                else:
                    update[n].fill_(value)
            local[c] = copy.deepcopy(update)
            method.collect_update(c, update)
        method.server_aggre()
        weighted = (3 * 10 + 5 * 20) / 8
        for n, got in method.global_state.items():
            if n in trained_masks[0]:
                a, b = trained_masks[0][n], trained_masks[1][n]
                expected = original[n].clone()
                expected[a & ~b] = 10.
                expected[b & ~a] = 20.
                expected[a & b] = weighted
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
                for c in (0, 1):
                    next_mask = method.selector.masks(method.masks[c])[n]
                    personal = local[c][n].clone()
                    personal[next_mask] = got[next_mask]
                    torch.testing.assert_close(method.client_states[c][n], personal, rtol=0, atol=0)
            else:
                torch.testing.assert_close(got, torch.full_like(got, weighted), rtol=0, atol=0)
        before = copy.deepcopy(method.state_dict())
        method.global_model()
        method.personal_model(0)
        method.personal_model(1)
        assert_nested(self, before, method.state_dict())
        self.assertEqual(method.completed_rounds, 1)
        self.assertNotEqual(method.selector.digest(method.masks[0]), method.selector.digest(method.last_training_masks[0]))

    def test_local_masks_freeze_parameters_moments_clocks_and_resume(self):
        method = method_for()
        loaders = {c: DataLoader(dataset(n, 30+c), batch_size=2) for c, n in ((0, 3), (1, 5))}
        frozen = {n: p.detach().clone() for n, p in method.model.named_parameters() if not p.requires_grad}
        saw_inactive_history = False
        for rnd in range(2):
            for c, loader in loaders.items():
                masks = method.selector.masks(method.masks[c])
                old_values = copy.deepcopy(method.client_states[c])
                old_state = copy.deepcopy(named_optimizer_states(method, c)) if c in method.optimizer_states else {}
                loss = method.client_train(c, loader, rnd)
                self.assertTrue(torch.isfinite(torch.tensor(loss)))
                now = named_optimizer_states(method, c)
                for n, state in now.items():
                    if n not in masks:
                        self.assertTrue((state['step'] == (rnd+1)*len(loader)).all())
                        continue
                    mask = masks[n]
                    torch.testing.assert_close(method.client_states[c][n][~mask], old_values[n][~mask], rtol=0, atol=0)
                    old_steps = old_state[n]['step'] if old_state else torch.zeros_like(state['step'])
                    torch.testing.assert_close(state['step'], old_steps + mask.long()*len(loader), rtol=0, atol=0)
                    if old_state:
                        saw_inactive_history |= bool(((old_steps > 0) & ~mask).any())
                        for k in ('step', 'exp_avg', 'exp_avg_sq'):
                            torch.testing.assert_close(state[k][~mask], old_state[n][k][~mask], rtol=0, atol=0)
                for n, p in method.model.named_parameters():
                    if n in frozen:
                        torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
            before_optimizer = copy.deepcopy(method.optimizer_states)
            method.server_aggre()
            assert_nested(self, before_optimizer, method.optimizer_states)
        self.assertTrue(saw_inactive_history)
        restored = method_for()
        restored.load_state_dict(copy.deepcopy(method.state_dict()))
        assert_nested(self, method.state_dict(), restored.state_dict())
        for candidate in (method, restored):
            for c, loader in loaders.items():
                candidate.client_train(c, loader, 2)
            candidate.server_aggre()
        assert_nested(self, method.state_dict(), restored.state_dict())
        self.assertTrue(any(not torch.equal(method.client_states[0][n], method.client_states[1][n])
                            for n in method.encoder_names))

    def test_activity_communication_and_scope_restore_validation(self):
        method = method_for()
        tracker = SAMEfficiencyTracker(method.model, list(method.client_weights), method.model.reference_params,
                                       parameter_activity=method.parameter_activity)
        s = tracker.snapshot()
        self.assertEqual(s['trainable_params'], method.selector.active_count + method.selector.always_count)
        self.assertGreater(s['gradient_candidate_params'], s['trainable_params'])
        payloads = method.communication_payloads()
        for c, (up, down) in payloads.items():
            expected = s['trainable_params']*4 + method.selector.index_bytes(method.masks[c])
            self.assertEqual((up, down), (expected, expected))
        state = copy.deepcopy(method.state_dict())
        state['fedspu_contract']['broadcast'] = 'full_model'
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            method.load_state_dict(state)
        self.assertEqual(selection_metric(method.args), 'P_val')


def fake_nuclei_loaders(args, unseen):
    def loaders(split):
        return {c: DataLoader(dataset(1, 100*split+c), batch_size=args.batch,
                              shuffle=split == 1, generator=torch.Generator() if split == 1 else None)
                for c in range(7) if c != unseen}
    return loaders(1), loaders(2), loaders(3), DataLoader(dataset(1, 400), batch_size=1)


def run_small(directory, *extra):
    args = args_for('--save_path', directory, '--iters', '4', '--checkpoint_every', '2', '--patience', '0', *extra)
    with patch('network.SAM.sam_seg.build_sam_segmenter', small_model), \
            patch('main_sam.get_nuclei_loaders', fake_nuclei_loaders), \
            patch('main_sam.identify_checkpoint', lambda a: setattr(a, 'checkpoint_sha256', 'test-weights')), \
            contextlib.redirect_stdout(io.StringIO()):
        main_sam.run_single_experiment(args, 6)
    prefix = str(Path(directory)/'fedspu_sam_unseen6_seed0')
    return prefix, json.loads(Path(prefix+'_result.json').read_text())


class FedSPUEntryTests(unittest.TestCase):
    def test_main_resume_matches_uninterrupted_private_models_masks_and_adam(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, ra = run_small(str(Path(tmp)/'full'))
            original = FedSPUSAM.client_train
            def crash(self, client, loader, round_idx):
                if round_idx == 3:
                    raise RuntimeError('simulated interrupted round')
                return original(self, client, loader, round_idx)
            with patch.object(FedSPUSAM, 'client_train', crash), self.assertRaises(RuntimeError):
                run_small(str(Path(tmp)/'resume'))
            b, rb = run_small(str(Path(tmp)/'resume'), '--resume')
            self.assertEqual(ra, rb)
            self.assertEqual(ra['selection_metric'], 'P_val')
            self.assertEqual(ra['X_val'], ra['P_val'])
            table = build_markdown({'fedspu_sam': {6: ra}}, [], 'FedSPU test', 7)
            self.assertIn('单轮可更新坐标', table)
            self.assertIn('稠密前向和反向', table)
            for suffix in ('.pth', '_last.pth'):
                left, right = (torch.load(p+suffix, weights_only=False) for p in (a, b))
                assert_nested(self, left['method'], right['method'])
            self.assertEqual(read_jsonl(a+'_evals.jsonl'), read_jsonl(b+'_evals.jsonl'))

    def test_dual_backbone_launcher_and_fixed_recipe(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        for k in ('SAM_FLAT_OUTPUT', 'SAM_SAVE_DIR', 'SAM_SELECTION_POLICY', 'SAM_RECIPE'):
            env.pop(k, None)
        plan = []
        for script in ('run_sam_benchmark.sh', 'run_medsam_benchmark.sh'):
            r = subprocess.run(['bash', script, '5', 'fedspu_sam', 'all'], cwd=ROOT,
                               env=env, capture_output=True, text=True, check=True)
            plan.extend(json.loads(l) for l in r.stdout.splitlines())
        self.assertEqual(len(plan), 14)
        for item in plan:
            args = main_sam.parse_args(item['command'][3:])
            self.assertEqual(args.alg, 'fedspu_sam')
            self.assertEqual((args.spu_target_fraction, args.lr, args.weight_decay), (.5, 1e-4, 0.))
            self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 1, 40, 50))
        for options in (['--recipe', 'legacy'], ['--weight_decay', '.01'], ['--spu_target_fraction', '0']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                args_for(*options)


if __name__ == '__main__':
    unittest.main()
