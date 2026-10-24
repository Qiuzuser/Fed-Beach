"""PEGO math, group-wise federation and recoverable training on CPU."""
import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.fedpego import fedpego
from main_leave_one_out import parse_args
from network.common.lora import LoRALinear
from network.common.pego import PEGOLinear, PEGOQKVLinear, inject_pego, pego_penalties
from tests.test_clip_efficiency import _FakeVisual, _FakeTextTransformer
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.recording import record_training, refresh_curves
from util.clip.evaluation import _experiment_fingerprint, load_resume, save_last_checkpoint


class TinyPEGO(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = PEGOQKVLinear(nn.Linear(3, 9), r=2, groups=4)
        self.full_biomedclip_params = 36

    def forward(self, x):
        return self.proj(x).reshape(-1, 3, 3).sum(dim=1)


class CLIPPEGOTests(unittest.TestCase):
    def algorithm_and_loaders(self):
        args = parse_args(['--alg', 'fedpego', '--device', 'cpu', '--lora_r', '2'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        server = TinyPEGO()
        with patch('alg.CLIP.fedpego.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = fedpego(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 3), torch.arange(n) % 3),
                              batch_size=2) for n in (4, 12)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_group_forward_is_sum_and_matches_rank16_parameter_budget(self):
        torch.manual_seed(7)
        base = nn.Linear(5, 3)
        grouped = PEGOLinear(copy.deepcopy(base), r=4, groups=4)
        ordinary = LoRALinear(copy.deepcopy(base), r=16)
        self.assertEqual(sum(p.numel() for p in grouped.parameters() if p.requires_grad),
                         sum(p.numel() for p in ordinary.parameters() if p.requires_grad))
        self.assertFalse(torch.equal(grouped.adapter.lora_A[0], grouped.adapter.lora_A[1]))
        x = torch.randn(2, 6, 5)
        torch.testing.assert_close(grouped(x), base(x), atol=0, rtol=0)
        with torch.no_grad():
            for b in grouped.adapter.lora_B:
                b.normal_()
        delta = sum(b @ a for a, b in zip(grouped.adapter.lora_A, grouped.adapter.lora_B))
        expected = nn.functional.linear(x, base.weight + delta, base.bias)
        torch.testing.assert_close(grouped(x), expected)

    def test_penalties_and_gradients_match_official_dense_products(self):
        torch.manual_seed(19)
        model = PEGOLinear(nn.Linear(5, 3), r=2, groups=4)
        with torch.no_grad():
            for b in model.adapter.lora_B:
                b.normal_()
        weight = model.linear.weight
        deltas = [b @ a for a, b in zip(model.adapter.lora_A, model.adapter.lora_B)]
        # Official published code orientation; entrywise L1, no averaging.
        expected_preserve = sum((weight @ delta.T).abs().sum() for delta in deltas)
        expected_diversify = sum((deltas[i] @ deltas[j].T).abs().sum()
                                 for i in range(4) for j in range(i + 1, 4))
        parameters = [p for p in model.parameters() if p.requires_grad]
        expected_grad = torch.autograd.grad(expected_preserve + expected_diversify, parameters)
        for recompute in (False, True):
            p, d = pego_penalties(model, recompute=recompute)
            torch.testing.assert_close(p, expected_preserve)
            torch.testing.assert_close(d, expected_diversify)
            actual_grad = torch.autograd.grad(p + d, parameters)
            for actual, expected in zip(actual_grad, expected_grad):
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        single = PEGOLinear(nn.Linear(5, 3), r=2, groups=1)
        self.assertEqual(pego_penalties(single)[1].item(), 0.)

    def test_every_layer_and_qkv_in_both_towers_participates(self):
        model = nn.Module()
        model.visual, model.text = inject_pego(_FakeVisual(), _FakeTextTransformer(), 4, 4)
        count = 0
        for module in model.modules():
            if isinstance(module, (PEGOLinear, PEGOQKVLinear)):
                for _, group in module.projection_groups():
                    count += 1
                    with torch.no_grad():
                        for b in group.lora_B:
                            b.normal_()
        self.assertEqual(count, 12)  # 2 layers x 2 towers x 3 projections
        p, d = pego_penalties(model)
        (p + d).backward()
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, 'lora_' in name)
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.count_nonzero().item(), 0)
            else:
                self.assertIsNone(parameter.grad)

    def test_aggregation_keeps_each_projection_and_group_separate(self):
        algorithm, _ = self.algorithm_and_loaders()
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        for cid, client in enumerate(algorithm.client_model):
            with torch.no_grad():
                for index, (_, p) in enumerate((n, p) for n, p in client.named_parameters()
                                               if p.requires_grad):
                    p.fill_(100 * cid + index if cid < 2 else float('nan'))
        algorithm.server_aggre()
        for index, (name, p) in enumerate((n, p) for n, p in algorithm.server_model.named_parameters()
                                         if p.requires_grad):
            torch.testing.assert_close(p, torch.full_like(p, 75 + index))
            for cid in (0, 1):
                torch.testing.assert_close(dict(algorithm.client_model[cid].named_parameters())[name], p)
            self.assertTrue(torch.isnan(dict(algorithm.client_model[2].named_parameters())[name]).all())
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        expected_bytes = sum(p.numel() * p.element_size() for p in algorithm.server_model.parameters()
                             if p.requires_grad) * 2 * 2
        stats = tracker.snapshot()['overall']
        self.assertEqual(stats['cumulative_upload_bytes'] + stats['cumulative_download_bytes'],
                         expected_bytes)

    def test_adam_objective_resume_and_loss_records(self):
        torch.manual_seed(5)
        algorithm, loaders = self.algorithm_and_loaders()
        self.assertIsInstance(algorithm.optimizers[0], torch.optim.Adam)
        self.assertEqual(algorithm.optimizers[0].defaults['lr'], 5e-4)
        self.assertEqual(algorithm.optimizers[0].defaults['weight_decay'], 0.)
        base = algorithm.client_model[0].proj.linear.weight.detach().clone()
        result = algorithm.client_train(0, loaders[0], 0)
        components = result[2]
        self.assertAlmostEqual(result[0], components['classification_loss'] +
                               .001 * (components['preserve_loss'] + components['diversify_loss']), places=5)
        torch.testing.assert_close(algorithm.client_model[0].proj.linear.weight, base, rtol=0, atol=0)
        algorithm.client_train(1, loaders[1], 0)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'pego.pth')
            record_training(path, 1, 0, 1, result[0], .1, 4, components)
            refresh_curves(path)
            self.assertTrue((Path(tmp) / 'pego_training_components.png').is_file())
            with (Path(tmp) / 'pego_training_components.csv').open() as stream:
                self.assertAlmostEqual(float(next(csv.DictReader(stream))['preserve_loss']),
                                       components['preserve_loss'])
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            for cid in (0, 1):
                algorithm.client_train(cid, loaders[cid], 1)
            algorithm.server_aggre()
            expected = copy.deepcopy(algorithm.server_model.state_dict())
            restored, _ = self.algorithm_and_loaders()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            self.assertEqual(load_resume(restored, path, tracker=restored_tracker)['start_iter'], 1)
            for cid in (0, 1):
                restored.client_train(cid, loaders[cid], 1)
            restored.server_aggre()
        for key, value in restored.server_model.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        for old, new in zip(algorithm.optimizers, restored.optimizers):
            for key, state in old.state_dict()['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(new.state_dict()['state'][key][name], value, rtol=0, atol=0)

    def test_defaults_fingerprint_and_independent_rank16_comparison(self):
        args = parse_args(['--alg', 'fedpego'])
        self.assertEqual((args.model, args.lora_r, args.pego_groups), ('biomedclip_pego', 4, 4))
        self.assertEqual((args.lr, args.weight_decay, args.pego_lambda, args.lora_dropout),
                         (5e-4, 0., 1e-3, 0.))
        fingerprint = _experiment_fingerprint(args)
        args.pego_groups = 2
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)
        args.pego_groups, args.pego_lambda = 4, .002
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)
        self.assertEqual(parse_args(['--alg', 'fedavglora', '--lora_r', '16']).lora_r, 16)
        self.assertEqual(parse_args(['--alg', 'fedavglora']).lora_r, 2)


if __name__ == '__main__':
    unittest.main()
