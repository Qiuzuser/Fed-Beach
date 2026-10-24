"""Unified LoRA factor inventory, exact PEGO gradients, persistence and launch scope."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

import main_clip
from alg.CLIP.unified import build_federated_method
from network.CLIP.unified_lora import ProjectionResidual
from tests.test_clip_unified import args_for, assert_state, frame, tiny_model
from util.clip.protocol import LORA_METHODS, ROOT
from util.clip.federated_efficiency import FederatedCosts


class UnifiedLoRAFrameworkTests(unittest.TestCase):
    def test_inventory_and_group_alignment_follow_actual_tower_shapes(self):
        for backbone in ('biomedclip', 'openai_clip'):
            paired = None
            for name in LORA_METHODS:
                args = args_for(name, backbone)
                model = tiny_model(args)
                summary = model.lora_summary
                self.assertEqual(summary['targets'], 72)
                self.assertEqual(summary['factor_tensors'], 576 if name == 'fedpego' else 144)
                self.assertEqual(summary['trainable_parameters'], sum(p.numel() for p in model.parameters() if p.requires_grad))
                self.assertEqual([summary['towers'][t]['targets'] for t in ('vision', 'text')], [36, 36])
                factors = [torch.cat([g.lora_A for g in e['residual'].groups], dim=0).detach().clone()
                           for e in model.lora_entries]
                if paired is None:
                    paired = factors
                else:
                    assert_state(self, factors, paired)
                for entry in model.lora_entries:
                    groups = entry['residual'].groups
                    self.assertEqual(len({g.lora_A.untyped_storage().data_ptr() for g in groups}), len(groups))
                    self.assertTrue(all(torch.count_nonzero(g.lora_B) == 0 for g in groups))
                images = torch.randn(2, 3, 8, 8)
                with torch.no_grad():
                    before = model(images).clone()
                    for entry in model.lora_entries:
                        if entry['label'].startswith('text.'):
                            for group in entry['residual'].groups:
                                group.lora_B.normal_(std=.03)
                    after = model(images)
                self.assertFalse(torch.equal(before, after), 'Text features must be recomputed after text LoRA updates')

    def test_pego_recomputation_preserves_exact_loss_and_gradients_and_reduces_saved_tensors(self):
        torch.manual_seed(9)
        group = ProjectionResidual(64, 48, 4, torch.Generator().manual_seed(10))
        weight = torch.randn(48, 64)
        for part in group.groups:
            torch.nn.init.normal_(part.lora_B, std=.1)
        parameters = list(group.parameters())
        deltas = [g.lora_B @ g.lora_A for g in group.groups]
        expected = sum((weight @ delta.T).abs().sum() for delta in deltas)
        expected += sum((deltas[i] @ deltas[j].T).abs().sum() for i in range(4) for j in range(i + 1, 4))
        expected_grad = torch.autograd.grad(expected, parameters)
        counts = {}
        gradients = {}
        for recompute in (False, True):
            saved = []
            def pack(tensor):
                saved.append(tensor.numel())
                return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                preserve, diversify = group.penalties(weight, recompute=recompute)
            counts[recompute] = sum(saved)
            loss = preserve + diversify
            gradients[recompute] = torch.autograd.grad(loss, parameters)
            torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
            for actual, reference in zip(gradients[recompute], expected_grad):
                torch.testing.assert_close(actual, reference, rtol=5e-5, atol=5e-5)
        for actual, reference in zip(gradients[True], gradients[False]):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertLess(counts[True], counts[False])

    def test_broadcast_and_evaluation_preserve_client_moments_and_private_factors(self):
        loaders = {c: DataLoader(TensorDataset(torch.randn(n, 3, 8, 8), torch.arange(n) % 8),
                                batch_size=2, generator=torch.Generator()) for c, n in ((0, 3), (1, 1))}
        for name in LORA_METHODS:
            args = args_for(name)
            method = build_federated_method(args, {0: 3, 1: 1}, tiny_model(args))
            costs = FederatedCosts(method)
            for r in range(2):
                for client, loader in loaders.items():
                    stats = method.client_train(client, loader, r)
                    self.assertEqual(stats['images'], len(loader.dataset))
                    self.assertEqual(stats['skipped_singleton_samples'], 0)
                moments = copy.deepcopy(method.optimizer_states)
                private = copy.deepcopy(method.private)
                method.aggregate()
                method.global_model()
                for client in loaders:
                    method.personal_model(client)
                assert_state(self, moments, method.optimizer_states)
                assert_state(self, private, method.private)
                costs.communication(method.payloads())
                costs.communication(method.payloads(evaluation=True), evaluation=True)
            for client, state in method.optimizer_states.items():
                for entry in state['state'].values():
                    self.assertEqual(int(entry['step']), 4 if client == 0 else 2)
                    self.assertEqual(entry['exp_avg'].dtype, torch.float32)
                    self.assertEqual(entry['exp_avg_sq'].dtype, torch.float32)
                self.assertEqual(state['param_groups'][0]['lr'], method.learning_rate(client))
            shared_bytes = sum(p.numel() * p.element_size() for p in method.shared.values())
            private_bytes = sum(p.numel() * p.element_size() for p in method.private[0].values())
            result = costs.snapshot()
            self.assertEqual(result['communication_bytes'], 2 * 2 * (2 * shared_bytes + 2 * private_bytes))
            self.assertEqual(result['evaluation_upload_bytes'], 4 * private_bytes)
            self.assertEqual(result['evaluation_download_bytes'], 4 * private_bytes)
            self.assertEqual(result['trainable_parameters'], method.model.lora_summary['trainable_parameters'])

    def test_factor_layout_is_saved_with_complete_best_state_and_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = args_for('fedpego', 'openai_clip', '--rounds', '1')
            args.output, args.unseen = Path(temporary), 5
            result = main_clip.run_experiment(args, frame(), {'fixture': 'six_clients'}, {'fixture': True}, tiny_model)
            layout = json.loads((args.output / 'lora_layout.json').read_text())
            self.assertEqual(layout, result['lora_layout'])
            state = torch.load(args.output / 'best.pth', weights_only=False)['method']
            self.assertEqual(state['contract']['lora_layout'], layout)
            self.assertTrue(all('lora_A' in n or 'lora_B' in n for n in state['shared']))
            self.assertNotIn(5, state['steps'])
            self.assertEqual(result['selection_metric'], 'G_val')
            self.assertEqual(result['G'], result['P'])

    def test_model_launchers_select_lora_full_lora_and_alias(self):
        env = {**os.environ, 'CLIP_PLAN_ONLY': '1', 'CLIP_UNIFIED_PYTHON': sys.executable,
               'CLIP_BACKBONES': 'both'}
        for script, backbone in (('run_biomedclip_benchmark.sh', 'biomedclip'),
                                 ('run_openai_clip_benchmark.sh', 'openai_clip')):
            for arguments, count, methods in ((['0,1', 'lora', 'all'], 18, set(LORA_METHODS)),
                    (['0', 'full_lora', 'all'], 24, {'fedavg', *LORA_METHODS}),
                    (['0', 'fedlora', '0'], 1, {'fedavglora'})):
                output = subprocess.check_output(['bash', str(ROOT / script), *arguments],
                                                 cwd=ROOT, env=env, text=True)
                tasks = [json.loads(row) for row in output.splitlines()]
                self.assertEqual(len(tasks), count)
                self.assertEqual(sum(t['trials'] for t in tasks), count * 3)
                self.assertEqual({t['method'] for t in tasks}, methods)
                self.assertEqual({t['backbone'] for t in tasks}, {backbone})


if __name__ == '__main__':
    unittest.main()
