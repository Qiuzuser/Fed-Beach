"""Check the official CLIP-LoRA recipe and its federated budget adaptation."""
import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.fedavglora import _lora_communication, fedavglora
from main_leave_one_out import parse_args
from network.common.lora import LoRALinear, LoRAQKVLinear, inject_lora
from network.CLIP.models import BiomedCLIPLoRAClassifier
from tests.test_clip_efficiency import _FakeVisual, _FakeTextTransformer, _FakePooler
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import _experiment_fingerprint, load_resume, save_last_checkpoint


class TinyLoRAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LoRALinear(nn.Linear(4, 2), 2, 1.0, dropout=.25, use_rslora=True)
        self.full_biomedclip_params = sum(p.numel() for p in self.proj.linear.parameters())

    def forward(self, x):
        return self.proj(x)


class CLIPFedAvgLoRATests(unittest.TestCase):
    def test_official_defaults_and_fedsa_defaults_are_separate(self):
        args = parse_args(['--alg', 'fedavglora'])
        self.assertEqual((args.lr, args.lora_r, args.lora_alpha), (2e-4, 2, 1.0))
        self.assertEqual((args.lora_dropout, args.weight_decay, args.lora_eta_min), (.25, .01, 1e-6))
        self.assertEqual((args.batch, args.iters, args.wk_iters), (32, 200, 1))
        fingerprint = _experiment_fingerprint(args)
        args.lora_dropout = 0
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)
        args = parse_args(['--alg', 'fedsalora'])
        self.assertEqual((args.lr, args.lora_r, args.lora_alpha), (2e-2, 8, 16.0))
        self.assertEqual((args.lora_dropout, args.weight_decay), (.05, 0))

    def test_fused_qkv_matches_three_independent_official_linear_branches(self):
        torch.manual_seed(3)
        base = nn.Linear(4, 12)
        fused = LoRAQKVLinear(copy.deepcopy(base), 2, 1.0, .25,
                             use_rslora=True, independent_dropout=True)
        branches = []
        with torch.no_grad():
            for index, kind in enumerate(('q', 'k', 'v')):
                linear = nn.Linear(4, 4)
                linear.weight.copy_(base.weight[index * 4:(index + 1) * 4])
                linear.bias.copy_(base.bias[index * 4:(index + 1) * 4])
                branch = LoRALinear(linear, 2, 1.0, .25, use_rslora=True)
                getattr(fused, f'lora_B_{kind}').normal_()
                branch.lora_A.copy_(getattr(fused, f'lora_A_{kind}'))
                branch.lora_B.copy_(getattr(fused, f'lora_B_{kind}'))
                branches.append(branch)
        x = torch.randn(8, 4)
        for training in (True, False):
            fused.train(training)
            for branch in branches:
                branch.train(training)
            torch.manual_seed(19)
            actual = fused(x)
            torch.manual_seed(19)
            expected = torch.cat([branch(x) for branch in branches], dim=-1)
            torch.testing.assert_close(actual, expected)
        self.assertAlmostEqual(fused.scale, 1 / math.sqrt(2))

    def test_all_layers_of_both_towers_train_only_qkv_ab(self):
        visual, text = inject_lora(_FakeVisual(), 2, 1, .25,
                                   _FakeTextTransformer(), official_clip_lora=True)
        layers = [block.attn.qkv for block in visual.trunk.blocks]
        layers += [getattr(layer.attention.self, kind)
                   for layer in text.encoder.layer for kind in ('query', 'key', 'value')]
        self.assertEqual(len(layers), 8)
        for layer in layers:
            self.assertAlmostEqual(layer.scale, 1 / math.sqrt(2))
            self.assertEqual(layer.dropout.p, .25)
            layer(torch.randn(6, 4)).square().sum().backward()
            self.assertTrue(all(p.grad is None for p in layer.linear.parameters()))
            self.assertTrue(all(p.grad is not None for n, p in layer.named_parameters()
                                if 'lora_' in n))
        for model in (visual, text):
            self.assertTrue(all(p.requires_grad == ('lora_' in n)
                                for n, p in model.named_parameters()))

    def test_classifier_preserves_frozen_projections_and_fixed_logit_scale(self):
        model = nn.Module()
        model.visual = _FakeVisual()
        model.text = nn.Module()
        model.text.transformer = _FakeTextTransformer()
        model.text.pooler = _FakePooler()
        model.text.proj = nn.Linear(4, 4)
        model.text.config = SimpleNamespace(pad_token_id=0)
        model.logit_scale = nn.Parameter(torch.tensor(1.0))
        with patch('network.CLIP.models.open_clip.create_model_and_transforms',
                   return_value=(model, None, None)), \
                patch('network.CLIP.models.open_clip.get_tokenizer',
                      return_value=lambda texts: torch.ones(len(texts), 4, dtype=torch.long)):
            classifier = BiomedCLIPLoRAClassifier(
                2, 2, 1, ['a', 'b'], dropout=.25, official_clip_lora=True)
        self.assertAlmostEqual(classifier.logit_scale.exp().item(), 100, places=4)
        self.assertTrue(all(not p.requires_grad for p in classifier.text_proj.parameters()))
        self.assertTrue(all(p.requires_grad == ('lora_' in n)
                            for n, p in classifier.named_parameters()))

    def test_server_averages_a_and_b_separately_excluding_held_out_nan(self):
        server = TinyLoRAModel()
        clients = [copy.deepcopy(server) for _ in range(3)]
        original = server.proj.linear.weight.detach().clone()
        with torch.no_grad():
            for client, a, b in zip(clients, (1., 3., float('nan')), (2., 4., float('nan'))):
                client.proj.lora_A.fill_(a)
                client.proj.lora_B.fill_(b)
        _lora_communication(server, clients, [.25, .75, 0.])
        torch.testing.assert_close(server.proj.lora_A, torch.full_like(server.proj.lora_A, 2.5))
        torch.testing.assert_close(server.proj.lora_B, torch.full_like(server.proj.lora_B, 3.5))
        for client in clients[:2]:
            torch.testing.assert_close(client.proj.lora_A, server.proj.lora_A)
            torch.testing.assert_close(client.proj.lora_B, server.proj.lora_B)
        torch.testing.assert_close(server.proj.linear.weight, original)
        self.assertTrue(torch.isnan(clients[2].proj.lora_A).all())
        # Product of the two means is deliberately not the mean of BA products.
        self.assertFalse(torch.allclose(server.proj.lora_B @ server.proj.lora_A,
                                       torch.full((2, 4), 19.0)))

    def algorithm_and_loaders(self):
        args = parse_args(['--alg', 'fedavglora', '--iters', '3', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 2, 2
        args.dataset, args.model = 'tiny', 'biomedclip_lora'
        server = TinyLoRAModel()
        with patch('alg.CLIP.fedavglora.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = fedavglora(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 2),
                              batch_size=2, shuffle=False) for n in (2, 6)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_adamw_sample_weights_cosine_steps_and_resume_are_exact(self):
        torch.manual_seed(5)
        algorithm, loaders = self.algorithm_and_loaders()
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        self.assertEqual([s.T_max if s else None for s in algorithm.schedulers], [3, 9, None])
        optimizer = algorithm.optimizers[0]
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(optimizer.defaults['betas'], (.9, .999))
        self.assertEqual(optimizer.defaults['weight_decay'], .01)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        tracker.complete_round()
        self.assertAlmostEqual(algorithm.optimizers[0].param_groups[0]['lr'],
                               algorithm.optimizers[1].param_groups[0]['lr'])
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'lora.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None,
                                 tracker=tracker)
            for cid in (0, 1):
                algorithm.client_train(cid, loaders[cid], 1)
            algorithm.server_aggre()
            expected = copy.deepcopy(algorithm.server_model.state_dict())
            expected_lr = algorithm.optimizers[1].param_groups[0]['lr']
            restored, _ = self.algorithm_and_loaders()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            resumed = load_resume(restored, path, tracker=restored_tracker)
            self.assertEqual(resumed['start_iter'], 1)
            self.assertEqual(restored.schedulers[1].last_epoch, 3)
            for cid in (0, 1):
                restored.client_train(cid, loaders[cid], 1)
            restored.server_aggre()
        for key, value in expected.items():
            torch.testing.assert_close(restored.server_model.state_dict()[key], value,
                                       rtol=0, atol=0)
        self.assertEqual(restored.optimizers[1].param_groups[0]['lr'], expected_lr)
        changed = copy.deepcopy(restored.clip_checkpoint_state_dict())
        changed['schedulers'][0]['T_max'] += 1
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            restored.validate_clip_checkpoint_state_dict(changed)


if __name__ == '__main__':
    unittest.main()
