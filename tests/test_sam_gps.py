"""GPS source parity, train-only selection, fixed coordinate updates and resume."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedavggps_sam import FedAvgGPSSAM
from network.SAM.sam_gps import SAMGPSSelector, configure_gps
from network.SAM.sam_seg import SAMSegmenter
from tests.test_sam_fedspu import small_model, dataset, fake_nuclei_loaders
from tests.test_sam_fedsav2 import assert_nested
from tests.test_sam_main import read_jsonl
from tools.sam.summarize_sam import build_markdown
from util.sam.fixed_mask_adam import FixedMaskAdam
from util.sam.efficiency import SAMEfficiencyTracker
from util.sam.protocol import selection_metric

ROOT = Path(__file__).resolve().parents[1]


def args_for(*extra):
    return main_sam.parse_args(['--alg', 'fedavggps_sam', '--dataset', 'nuclei', '--device', 'cpu',
                                '--num_workers', '0', '--batch', '2', '--eval_batch', '2', *extra])


def make_method(*extra):
    torch.manual_seed(17)
    with patch('network.SAM.sam_seg.build_sam_segmenter', small_model):
        return FedAvgGPSSAM(args_for(*extra), {0: 3, 1: 5})


def loaders():
    return {c: DataLoader(dataset(n, 31+c), batch_size=2, shuffle=False, generator=torch.Generator().manual_seed(c))
            for c, n in ((0, 3), (1, 5))}


def trivial_sums(self, client, loader):
    n = self.train_sizes[client]
    values = {name: torch.ones(shape)*n for name, shape in self.selector.weight_shapes.items()}
    return values, {'images': n, 'steps': len(loader), 'bce': 1.}


def prepared_method(*extra):
    method = make_method(*extra)
    with patch.object(FedAvgGPSSAM, '_client_gradient_sum', trivial_sums), contextlib.redirect_stdout(io.StringIO()):
        method.prepare_training(loaders())
    return method


class GPSSelectionTests(unittest.TestCase):
    def test_real_scope_parameter_budget_and_initial_forward(self):
        with torch.device('meta'):
            model = configure_gps(SAMSegmenter(None, num_classes=1))
        s = SAMGPSSelector(model, 1)
        self.assertEqual((s.candidate_count, s.selection_gradient_count), (85147136, 84934656))
        self.assertEqual((s.selected_weight_count, s.bias_count, s.decoder_count), (82944, 82944, 3925733))
        self.assertEqual(s.selected_weight_count+s.dense_count, 4091621)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 88943333)
        self.assertFalse(any(p.requires_grad for n, p in model.image_encoder.blocks.named_parameters()
                             if 'norm' in n or 'pos' in n))
        self.assertTrue(model.mask_decoder.iou_token.weight.requires_grad)
        self.assertFalse(any(p.requires_grad for p in model.mask_decoder.iou_prediction_head.parameters()))
        baseline = small_model(args_for()).eval()
        selected = configure_gps(copy.deepcopy(baseline))
        images, _ = dataset(2, 0).tensors
        with torch.no_grad():
            torch.testing.assert_close(selected(images), baseline(images), rtol=0, atol=0)
        self.assertEqual(list(selected.state_dict()), list(baseline.state_dict()))

    def test_topk_matches_supplied_sam_code_and_ties_are_deterministic(self):
        method = make_method('--gps_k', '2')
        model, selector = method.model, method.selector
        source = ROOT/'archive/reference/SAM/code/Selective/GPS/SAM/utils_/pruning.py'
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'prune_by_percentile_gradient_perCell')
        namespace = {'np': np, 'torch': torch}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
        generator = torch.Generator().manual_seed(3)
        gradients = {}
        for name, p in model.named_parameters():
            if p.ndim == 2:
                # Distinct magnitudes avoid depending on NumPy's unspecified tie order.
                grad = torch.stack([torch.randperm(p.shape[1], generator=generator).float()+1
                                    for _ in range(p.shape[0])])
                grad[::2].neg_()
            else:
                grad = torch.ones_like(p)
            p.grad = grad
            if name in selector.weight_shapes:
                gradients[name] = grad
        with patch.object(torch.Tensor, 'cuda', lambda t, *a, **k: t), contextlib.redirect_stdout(io.StringIO()):
            original = namespace[function.name](model, 2)
        indices, _, _ = selector.select(gradients)
        for name, shape in selector.weight_shapes.items():
            expected = torch.zeros(shape, dtype=torch.bool)
            expected.scatter_(1, indices[name], True)
            torch.testing.assert_close(expected, original[name] == 0)
        zeros = {n: torch.zeros(s) for n, s in selector.weight_shapes.items()}
        tied, _, _ = selector.select(zeros)
        self.assertTrue(all(torch.equal(x, torch.tensor([0, 1]).expand_as(x)) for x in tied.values()))

    def test_signed_client_gradients_cancel_before_absolute_selection(self):
        method = make_method()
        initial = copy.deepcopy(method.model.state_dict())
        def sums(self, cid, loader):
            values = {n: torch.zeros(s) for n, s in self.selector.weight_shapes.items()}
            for v in values.values():
                v[:, 0] = 100 if cid == 0 else -100
                v[:, 1] = 2*self.train_sizes[cid]
            return values, {'images': self.train_sizes[cid], 'steps': len(loader), 'bce': 0.}
        with patch.object(FedAvgGPSSAM, '_client_gradient_sum', sums), contextlib.redirect_stdout(io.StringIO()):
            method.prepare_training(loaders())
        self.assertTrue(all((idx == 1).all() for idx in method.selected_indices.values()))
        self.assertTrue(all((scores == 2).all() for scores in method.selected_scores.values()))
        assert_nested(self, initial, method.model.state_dict())
        self.assertEqual(method.optimizer_states, {})
        self.assertEqual(method.selection_statistics['total_images'], 8)

    def test_gradient_pass_matches_pooled_training_mean_and_keeps_rng(self):
        method = make_method()
        local = loaders()
        initial = copy.deepcopy(method.model.state_dict())
        rng = torch.get_rng_state().clone()
        generator_states = {c: l.generator.get_state().clone() for c, l in local.items()}
        captured = {}
        original = method.selector.select
        def capture(gradients):
            captured.update({n: g.clone() for n, g in gradients.items()})
            return original(gradients)
        with patch.object(method.selector, 'select', capture), contextlib.redirect_stdout(io.StringIO()):
            method.prepare_training(local)
        assert_nested(self, initial, method.model.state_dict())
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for c, l in local.items():
            torch.testing.assert_close(l.generator.get_state(), generator_states[c], rtol=0, atol=0)
        x, y = (torch.cat([l.dataset.tensors[i] for l in local.values()]) for i in (0, 1))
        method.model.eval()
        names = list(method.selector.weight_shapes)
        params = dict(method.model.named_parameters())
        loss = method.segmentation_loss(method.model(x), y)
        reference = torch.autograd.grad(loss, [params[n] for n in names])
        for name, grad in zip(names, reference):
            torch.testing.assert_close(captured[name], grad, rtol=1e-4, atol=1e-7)
        self.assertEqual(method.selection_statistics['total_steps'], 5)
        self.assertEqual(method.selection_statistics['parameter_updates'], 0)
        with patch.object(method, '_client_gradient_sum', side_effect=AssertionError('selected again')):
            method.prepare_training(local)

    def test_selection_rejects_target_clients_and_restores_flags_after_failure(self):
        method = make_method()
        with self.assertRaisesRegex(ValueError, 'visible source'):
            method.prepare_training({**loaders(), 6: loaders()[0]})
        flags = {n: p.requires_grad for n, p in method.model.named_parameters()}
        rng = torch.get_rng_state().clone()
        with patch.object(method, '_client_gradient_sum', side_effect=RuntimeError('probe failed')), self.assertRaises(RuntimeError):
            method.prepare_training(loaders())
        self.assertFalse(method.selection_complete)
        self.assertEqual(flags, {n: p.requires_grad for n, p in method.model.named_parameters()})
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


class FixedMaskAdamTests(unittest.TestCase):
    def test_packed_state_matches_dense_adam_without_touching_other_coordinates(self):
        p = nn.Parameter(torch.arange(12).float().reshape(3, 4)/10)
        q = nn.Parameter(p.detach().clone())
        idx = torch.tensor([0, 3, 5, 9])
        opt = FixedMaskAdam([p], [idx])
        reference = torch.optim.Adam([q], lr=1e-4, weight_decay=0)
        original = p.detach().clone()
        inactive = torch.ones(p.numel(), dtype=torch.bool)
        inactive[idx] = False
        for step in range(4):
            p.grad = torch.arange(12).float().reshape_as(p) + step + .4
            q.grad = torch.zeros_like(q)
            q.grad.view(-1)[idx] = p.grad.flatten()[idx]
            opt.step(); reference.step()
        torch.testing.assert_close(p, q, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(p.flatten()[inactive], original.flatten()[inactive], rtol=0, atol=0)
        state = opt.state[p]
        self.assertEqual(state['exp_avg'].numel(), 4)
        self.assertTrue((state['step'] == 4).all())
        restored = FixedMaskAdam([nn.Parameter(p.detach().clone())], [idx])
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        assert_nested(self, restored.state_dict(), opt.state_dict())


class GPSFederationTests(unittest.TestCase):
    def test_shared_coordinate_fedavg_preserves_unselected_weights(self):
        method = prepared_method()
        original = copy.deepcopy(method.global_state)
        for cid, value in ((0, 10.), (1, 20.)):
            update = {n: torch.full(method.flat_indices[n].shape if n in method.flat_indices else p.shape, value)
                      for n, p in method.global_state.items()}
            method.collect_update(cid, update)
        method.server_aggre()
        expected_value = (3*10+5*20)/8
        for n, value in method.global_state.items():
            if n in method.flat_indices:
                expected = original[n].clone()
                expected.view(-1)[method.flat_indices[n]] = expected_value
            else:
                expected = torch.full_like(value, expected_value)
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
        self.assertFalse(method.has_private_params)
        self.assertEqual(selection_metric(method.args), 'G_val')
        with torch.no_grad():
            x, _ = dataset(1, 90).tensors
            g = method.global_model()(x)
            torch.testing.assert_close(method.personal_model(0)(x), g, rtol=0, atol=0)

    def test_persistent_adam_fixed_mask_and_checkpoint_layout(self):
        method = prepared_method()
        data = loaders()
        initial = {n: p.detach().clone() for n, p in method.model.named_parameters()}
        mask_hash = method.selection_statistics['mask_sha256']
        for rnd in range(2):
            for cid, loader in data.items():
                method.client_train(cid, loader, rnd)
                states = method.optimizer_states[cid]['state']
                self.assertTrue(all((s['step'] == (rnd+1)*len(loader)).all() for s in states.values()))
            method.server_aggre()
        self.assertEqual(method.selection_statistics['mask_sha256'], mask_hash)
        for n, p in method.model.named_parameters():
            if n in method.flat_indices:
                inactive = torch.ones(p.numel(), dtype=torch.bool)
                inactive[method.flat_indices[n]] = False
                torch.testing.assert_close(p.flatten()[inactive], initial[n].flatten()[inactive], rtol=0, atol=0)
            elif not p.requires_grad:
                torch.testing.assert_close(p, initial[n], rtol=0, atol=0)
        restored = make_method()
        restored.load_state_dict(copy.deepcopy(method.state_dict()))
        for obj in (method, restored):
            for cid, loader in data.items():obj.client_train(cid, loader, 2)
            obj.server_aggre()
        assert_nested(self, method.state_dict(), restored.state_dict())
        corrupted = copy.deepcopy(method.state_dict())
        name = next(iter(corrupted['selected_indices']))
        corrupted['selected_indices'][name][0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'checksum'):
            restored.load_state_dict(corrupted)

    def test_selection_and_training_costs_are_counted_separately(self):
        method = prepared_method()
        tracker = SAMEfficiencyTracker(method.model, list(method.client_weights), method.model.reference_params,
                                       parameter_activity=method.parameter_activity)
        payload = method.selection_payloads()
        tracker.record_selection(payload, method.selection_statistics)
        self.assertEqual(tracker.completed_rounds, 0)
        self.assertEqual(tracker.upload_bytes, 2*(method.selector.selection_gradient_count*4+8))
        expected_mask_bytes = method.selector.selected_weight_count*8
        self.assertEqual(tracker.download_bytes, 2*expected_mask_bytes)
        tracker.complete_round(method.communication_payloads())
        snap = tracker.snapshot()
        self.assertEqual(snap['comm_bytes'], sum(sum(x) for x in payload.values())
                         + 4*snap['trainable_params']*2*2)
        self.assertEqual(snap['selection_statistics']['parameter_updates'], 0)
        with self.assertRaisesRegex(ValueError, 'once before'):
            tracker.record_selection(payload, method.selection_statistics)


def run_small(path, *extra):
    args = args_for('--save_path', path, '--iters', '3', '--checkpoint_every', '1', '--patience', '0', *extra)
    with patch('network.SAM.sam_seg.build_sam_segmenter', small_model), \
            patch('main_sam.get_nuclei_loaders', fake_nuclei_loaders), \
            patch('main_sam.identify_checkpoint', lambda a: setattr(a, 'checkpoint_sha256', 'test-weights')), \
            contextlib.redirect_stdout(io.StringIO()):
        main_sam.run_single_experiment(args, 6)
    prefix = str(Path(path)/'fedavggps_sam_unseen6_seed0')
    return prefix, json.loads(Path(prefix+'_result.json').read_text())


def omit_timing(value):
    if isinstance(value, dict):return {k: omit_timing(v) for k, v in value.items()
                                       if not isinstance(k, str) or 'seconds' not in k}
    if isinstance(value, list):return [omit_timing(v) for v in value]
    return value


class GPSEntryTests(unittest.TestCase):
    def test_round_zero_resume_reuses_selection_and_preserves_best_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            full_path, full = run_small(str(Path(tmp)/'full'))
            directory = str(Path(tmp)/'resume')
            with patch.object(FedAvgGPSSAM, 'client_train', side_effect=RuntimeError('first round interrupted')), self.assertRaises(RuntimeError):
                run_small(directory)
            prefix = str(Path(directory)/'fedavggps_sam_unseen6_seed0')
            zero = torch.load(prefix+'_last.pth', weights_only=False)
            self.assertEqual(zero['round'], 0)
            self.assertTrue(zero['method']['selection_complete'])
            self.assertTrue(zero['efficiency']['selection_recorded'])
            self.assertFalse(zero['method']['optimizer_states'])
            before = hashlib.sha256(Path(prefix+'_selection.json').read_bytes()).hexdigest()
            with patch.object(FedAvgGPSSAM, '_client_gradient_sum', side_effect=AssertionError('selection repeated')):
                resumed_path, resumed = run_small(directory, '--resume')
            self.assertEqual(before, hashlib.sha256(Path(prefix+'_selection.json').read_bytes()).hexdigest())
            self.assertEqual(omit_timing(full), omit_timing(resumed))
            self.assertEqual(resumed['X_val'], resumed['G_val'])
            self.assertEqual(resumed['A_G'], resumed['A_P'])
            for suffix in ('.pth', '_last.pth'):
                a, b = (torch.load(p+suffix, weights_only=False) for p in (full_path, resumed_path))
                assert_nested(self, omit_timing(a['method']), omit_timing(b['method']))
            self.assertEqual(omit_timing(read_jsonl(full_path+'_evals.jsonl')),
                             omit_timing(read_jsonl(resumed_path+'_evals.jsonl')))
            table = build_markdown({'fedavggps_sam': {6: resumed}}, [], 'GPS', 7)
            self.assertIn('一次性选参梯度上传', table)

    def test_launcher_exposes_gps_and_latest_selective_matrix(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        for key in ('SAM_FLAT_OUTPUT', 'SAM_SAVE_DIR', 'SAM_SELECTION_POLICY', 'SAM_RECIPE'):env.pop(key, None)
        for method, count in (('fedavggps_sam', 14), ('selective', 42)):
            plan = []
            for script in ('run_sam_benchmark.sh', 'run_medsam_benchmark.sh'):
                proc = subprocess.run(['bash', script, '5', method, 'all'], cwd=ROOT, env=env,
                                      text=True, capture_output=True, check=True)
                plan.extend(json.loads(x) for x in proc.stdout.splitlines())
            self.assertEqual(len(plan), count)
            self.assertEqual(len({x['log'] for x in plan}), count)
            methods = {x['method'] for x in plan}
            self.assertEqual(methods, {'fedavggps_sam'} if count == 14 else
                             {'fedavglateft_sam', 'fedspu_sam', 'fedavggps_sam'})
            for row in plan:
                args = main_sam.parse_args(row['command'][3:])
                self.assertEqual((args.lr, args.weight_decay, args.batch), (1e-4, 0., 4))
                self.assertEqual((args.eval_every, args.patience, args.min_train_rounds), (1, 40, 50))
        for options in (['--gps_k', '0'], ['--gps_k', '769'], ['--recipe', 'legacy'], ['--weight_decay', '.1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):args_for(*options)


if __name__ == '__main__':unittest.main()
