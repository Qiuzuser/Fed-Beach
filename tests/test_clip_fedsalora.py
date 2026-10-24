"""FedSA's private B, weighted A and global-evaluation extension on CPU."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.fedsalora import _salora_communication, fedsalora
from main_leave_one_out import parse_args
from network.common.lora import LoRALinear, inject_lora
from tests.test_clip_efficiency import _FakeVisual, _FakeTextTransformer
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import _experiment_fingerprint, load_resume, save_last_checkpoint


class TinyFedSAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(4, 2), 8, 16, dropout=.05)
        self.full_biomedclip_params = sum(p.numel() for p in self.proj.linear.parameters())

    def forward(self, x):
        return self.proj(x)


class CLIPFedSATests(unittest.TestCase):
    def make_algorithm(self):
        args = parse_args(['--alg', 'fedsalora', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 2, 2
        args.dataset = 'tiny'
        server = TinyFedSAModel()
        with patch('alg.CLIP.fedsalora.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = fedsalora(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 2),
                              batch_size=2, shuffle=False) for n in (4, 12)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_all_qkv_branches_use_standard_scaling_and_both_tower_dropout(self):
        visual, text = inject_lora(_FakeVisual(), 8, 16, .05,
                                   _FakeTextTransformer(), official_fedsa_lora=True)
        branches = [b.attn.qkv for b in visual.trunk.blocks]
        branches += [getattr(layer.attention.self, name)
                     for layer in text.encoder.layer for name in ('query', 'key', 'value')]
        self.assertEqual(len(branches), 8)
        for branch in branches:
            self.assertEqual(branch.scale, 2.)
            self.assertEqual(branch.dropout.p, .05)
            if hasattr(branch, 'independent_dropout'):
                self.assertTrue(branch.independent_dropout)
            x = torch.randn(8, 4)
            # Zero B must exactly preserve the frozen pretrained mapping.
            torch.testing.assert_close(branch(x), branch.linear(x), rtol=0, atol=0)
            with patch.object(branch.dropout, 'forward', wraps=branch.dropout.forward) as dropout:
                branch(x).square().sum().backward()
            self.assertEqual(dropout.call_count, 3 if hasattr(branch, 'head_dim') else 1)
        for tower in (visual, text):
            for name, param in tower.named_parameters():
                self.assertEqual(param.requires_grad, 'lora_' in name)
                if 'lora_' in name:
                    self.assertIsNotNone(param.grad)
                else:
                    self.assertIsNone(param.grad)

    def test_weighted_a_private_b_arithmetic_global_b_and_held_out_exclusion(self):
        algorithm, _ = self.make_algorithm()
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        with torch.no_grad():
            for model, a, b in zip(algorithm.client_model, (1., 3., float('nan')),
                                   (2., 4., float('nan'))):
                model.proj.lora_A.fill_(a)
                model.proj.lora_B.fill_(b)
        base = algorithm.server_model.proj.linear.weight.detach().clone()
        algorithm.server_aggre()
        self.assertFalse(algorithm._global_eval_ready)
        torch.testing.assert_close(algorithm.server_model.proj.lora_A,
                                   torch.full((8, 4), 2.5))
        self.assertTrue(torch.count_nonzero(algorithm.server_model.proj.lora_B) == 0)
        algorithm.prepare_global_evaluation([0, 1])
        torch.testing.assert_close(algorithm.server_model.proj.lora_B,
                                   torch.full((2, 8), 3.))
        for cid, b in ((0, 2.), (1, 4.)):
            torch.testing.assert_close(algorithm.client_model[cid].proj.lora_A,
                                       algorithm.server_model.proj.lora_A)
            torch.testing.assert_close(algorithm.client_model[cid].proj.lora_B,
                                       torch.full((2, 8), b))
        self.assertTrue(torch.isnan(algorithm.client_model[2].proj.lora_A).all())
        torch.testing.assert_close(algorithm.server_model.proj.linear.weight, base, rtol=0, atol=0)
        for invalid in ([0, 1, 2], [0], [0, 0, 1], []):
            with self.assertRaises(ValueError):
                algorithm.prepare_global_evaluation(invalid)
        with self.assertRaises(ValueError):
            _salora_communication(algorithm.server_model, algorithm.client_model, [.2, .5, 0.])

    def test_sgd_trains_both_matrices_and_private_b_resume_is_exact(self):
        torch.manual_seed(11)
        algorithm, loaders = self.make_algorithm()
        optimizer = algorithm.optimizers[0]
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.defaults['lr'], .02)
        self.assertEqual(optimizer.defaults['momentum'], 0.)
        self.assertEqual(optimizer.defaults['weight_decay'], 0.)
        self.assertFalse(hasattr(algorithm, 'schedulers'))
        before = copy.deepcopy(algorithm.client_model[0].state_dict())
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        for key in ('proj.lora_A', 'proj.lora_B'):
            self.assertFalse(torch.equal(before[key], algorithm.client_model[0].state_dict()[key]))
        torch.testing.assert_close(before['proj.linear.weight'],
                                   algorithm.client_model[0].proj.linear.weight, rtol=0, atol=0)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        tracker.record_evaluation()
        original_private = [m.proj.lora_B.detach().clone() for m in algorithm.client_model]
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'fedsa.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None,
                                 tracker=tracker)
            for cid in (0, 1):
                algorithm.client_train(cid, loaders[cid], 1)
            self.assertFalse(algorithm._global_eval_ready)
            algorithm.server_aggre()
            expected = [copy.deepcopy(m.state_dict()) for m in algorithm.client_model]
            restored, _ = self.make_algorithm()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            result = load_resume(restored, path, tracker=restored_tracker)
            self.assertEqual(result['start_iter'], 1)
            self.assertTrue(restored._global_eval_ready)
            for cid in range(3):
                torch.testing.assert_close(restored.client_model[cid].proj.lora_B,
                                           original_private[cid], rtol=0, atol=0)
            for cid in (0, 1):
                restored.client_train(cid, loaders[cid], 1)
            restored.server_aggre()
        for model, state in zip(restored.client_model, expected):
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, state[key], rtol=0, atol=0)
        changed = copy.deepcopy(restored.clip_checkpoint_state_dict())
        changed['train_sample_counts'][0] += 1
        with self.assertRaisesRegex(ValueError, 'sample counts'):
            restored.validate_clip_checkpoint_state_dict(changed)
        with self.assertRaises(RuntimeError):
            restored.client_train(2, loaders[0], 2)

    def test_official_defaults_overrides_and_resume_fingerprint(self):
        args = parse_args(['--alg', 'fedsalora'])
        self.assertEqual((args.lr, args.lora_r, args.lora_alpha, args.lora_dropout,
                          args.weight_decay), (.02, 8, 16., .05, 0.))
        self.assertEqual((args.batch, args.iters, args.wk_iters), (32, 200, 1))
        fingerprint = _experiment_fingerprint(args)
        args.lora_dropout = .1
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)
        args = parse_args(['--alg', 'fedsalora', '--lr', '.005', '--lora_dropout', '.1'])
        self.assertEqual((args.lr, args.lora_dropout), (.005, .1))


if __name__ == '__main__':
    unittest.main()
