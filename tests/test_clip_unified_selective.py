"""Selective scope, phase reset, contributor aggregation, and complete-run recovery."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from open_clip.transformer import VisionTransformer as OpenAIVision

import main_clip
from alg.CLIP.unified import build_federated_method
from alg.CLIP.unified_selective import UnifiedSelectiveFederation
from alg.CLIP.unified_fedspu import UnifiedFedSPUCLIP
from network.CLIP.unified_selective import UnifiedSelectiveCLIP
from network.CLIP.fedspu import CLIPNeuronSelector
from tests.test_clip_unified import assert_state, frame
from tests.test_clip_unified_prompt import TinyBiomed, TinyOpenAI, Tokenizer
from tools.clip.run_clip_unified import make_plan
from util.clip.protocol import SELECTIVE_METHODS, CLASS_NAMES, TEMPLATE, recipe
from util.clip.federated_efficiency import FederatedCosts


class Visual(nn.Module):
    """Give the reduced Biomed fixture the native visual-forward interface."""
    def __init__(self, visual):
        super().__init__()
        self.trunk, self.head = visual.trunk, visual.head

    def forward(self, images):
        return self.head(self.trunk(F.interpolate(images, (8, 8))))


class SmallOpenAIVision(OpenAIVision):
    def forward(self, images):
        return super().forward(F.interpolate(images, (8, 8)))


def native_for(backbone):
    native = TinyBiomed() if backbone == 'biomedclip' else TinyOpenAI()
    if backbone == 'biomedclip':
        native.visual = Visual(native.visual)
        blocks = native.visual.trunk.blocks
    else:
        native.visual.__class__ = SmallOpenAIVision
        blocks = native.visual.transformer.resblocks
    blocks.append(copy.deepcopy(blocks[0]))
    return native


def args_for(method='lastkblocks', backbone='biomedclip', *extra):
    return main_clip.parse_args(['--alg', method, '--backbone', backbone, '--device', 'cpu',
        '--num_workers', '0', '--batch', '2', '--eval_batch', '2', '--rounds', '3',
        '--checkpoint_every', '1', '--patience', '0', '--min_train_rounds', '0', *extra])


def model_for(args):
    torch.manual_seed(args.seed)
    return UnifiedSelectiveCLIP(native_for(args.backbone), Tokenizer(256 if args.backbone == 'biomedclip' else 77), args)


def loaders_for(sizes):
    generator = torch.Generator().manual_seed(42)
    return {c: DataLoader(TensorDataset(torch.randn(n, 3, 8, 8, generator=generator),
                                      torch.arange(n) % 8), batch_size=2,
                          generator=torch.Generator().manual_seed(c)) for c, n in sizes.items()}


def without_timing(value):
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if 'seconds' not in str(k)}
    if isinstance(value, (list, tuple)):
        return [without_timing(v) for v in value]
    return value


class SelectiveModelTests(unittest.TestCase):
    def test_split_preserves_outputs_capacity_and_independent_original_gradients(self):
        for backbone in ('biomedclip', 'openai_clip'):
            torch.manual_seed(5)
            native = native_for(backbone).eval()
            reference_params = sum(p.numel() for p in native.parameters())
            tokens = Tokenizer(256 if backbone == 'biomedclip' else 77)
            images = torch.randn(3, 3, 8, 8)
            with torch.no_grad():
                reference = native.logit_scale.exp() * native.encode_image(images, normalize=True) @ native.encode_text(
                    tokens([TEMPLATE.format(class_name=c) for c in CLASS_NAMES]), normalize=True).T
            for method in SELECTIVE_METHODS:
                model = UnifiedSelectiveCLIP(copy.deepcopy(native), tokens, args_for(method, backbone))
                self.assertEqual(sum(p.numel() for p in model.backbone.parameters()), reference_params)
                self.assertEqual([len(v) for v in model.candidate_blocks.values()], [16, 16])
                with torch.no_grad():
                    torch.testing.assert_close(model(images), reference, rtol=0, atol=0)
                chosen = model.candidate_blocks[0]  # gradients must pass through the frozen second block
                model.select_parameters(chosen)
                before = {n: p.detach().clone() for n, p in model.named_parameters()}
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                             lr=2e-5, eps=1e-4, weight_decay=.01)
                model.training_objective(images, torch.tensor([0, 1, 2]))[0].backward()
                self.assertTrue(all(dict(model.named_parameters())[n].grad is not None for n in chosen))
                optimizer.step()
                changed = set()
                for name, parameter in model.named_parameters():
                    if name not in chosen:
                        self.assertIsNone(parameter.grad)
                        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
                    elif not torch.equal(parameter, before[name]):
                        changed.add(name)
                self.assertTrue(changed)
                self.assertTrue(changed.issubset(chosen))

    def test_ast_keeps_native_scale_image_L1_and_teacher_to_student_BC_KL(self):
        for backbone in ('biomedclip', 'openai_clip'):
            model = model_for(args_for('clipast', backbone))
            with torch.no_grad():
                dict(model.named_parameters())[model.candidate_blocks[0][0]].add_(.1)
            images, labels = torch.randn(3, 3, 8, 8), torch.tensor([0, 1, 2])
            student = model.image_features(images)
            teacher = F.normalize(model.teacher_visual(images), dim=-1)
            logits = model.backbone.logit_scale.exp() * student @ model.text_features.T
            targets = model.backbone.logit_scale.exp() * teacher @ model.text_features.T
            expected = F.cross_entropy(logits, labels) + F.l1_loss(student, teacher) + F.kl_div(
                F.log_softmax(logits, -1), F.log_softmax(targets, -1), log_target=True, reduction='sum') / logits.numel()
            loss, terms = model.training_objective(images, labels)
            torch.testing.assert_close(loss, expected, rtol=0, atol=0)
            self.assertEqual(float(terms['text_consistency']), 0.)
            loss.backward()
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.teacher_visual.parameters()))

    def test_fedspu_split_masks_have_same_budget_and_freeze_inactive_coordinates(self):
        for backbone in ('biomedclip', 'openai_clip'):
            args = args_for('fedspu', backbone)
            method = build_federated_method(args, {0: 3}, model_for(args))
            self.assertEqual(len(method.selector.shapes), 32)
            masks = method.selector.masks(method.exchange.masks[0])
            before = copy.deepcopy(method.shared)
            method.client_train(0, loaders_for({0: 3})[0], 0)
            for name, value in method.exchange.clients[0].items():
                torch.testing.assert_close(value[~masks[name]], before[name][~masks[name]], rtol=0, atol=0)
            self.assertEqual(sum(int(mask.sum()) for mask in masks.values()), method.selector.active_count)


class SelectiveFederationTests(unittest.TestCase):
    def test_fedspu_global_validation_download_reconstructs_global_without_changing_P(self):
        for backbone in ('biomedclip', 'openai_clip'):
            for fraction in (.5, 1.):
                with self.subTest(backbone=backbone, fraction=fraction):
                    args = args_for('fedspu', backbone, '--spu_neuron_fraction', str(fraction))
                    method = build_federated_method(args, {0: 2, 1: 4}, model_for(args))
                    for client in method.weights:
                        masks = method.selector.masks(method.exchange.masks[client])
                        update = {n: torch.where(masks[n], value + client + 1., value)
                                  for n, value in method.shared.items()}
                        method.exchange.collect(client, update)
                    method.aggregate()
                    before = copy.deepcopy(method.private)
                    expected_download = {}
                    for client in method.weights:
                        method.personal_model(client)
                        reconstructed = method.trainable_state()
                        masks = method.selector.masks(method.exchange.masks[client])
                        packet = {n: value[~masks[n]].clone() for n, value in method.shared.items()}
                        expected_download[client] = sum(t.numel() * t.element_size() for t in packet.values())
                        for name, value in packet.items():
                            reconstructed[name][~masks[name]] = value
                        assert_state(self, reconstructed, method.shared)
                        self.assertEqual(method.payloads(evaluation=True)[client], (0, expected_download[client]))
                    assert_state(self, before, method.private)
                    costs = FederatedCosts(method)
                    costs.communication(method.payloads(evaluation=True), evaluation=True)
                    self.assertEqual(costs.snapshot()['evaluation_download_bytes'], sum(expected_download.values()))
                    self.assertEqual(bool(sum(expected_download.values())), fraction < 1.)

    def test_layer_probe_does_not_update_weights_or_steps_and_matches_independent_gradients(self):
        args = args_for()
        method = build_federated_method(args, {0: 3}, model_for(args))
        loader = loaders_for({0: 3})[0]
        before = copy.deepcopy(method.shared)
        expected = [0., 0.]
        for images, labels in loader:
            method.model.zero_grad(set_to_none=True)
            F.cross_entropy(method.model(images), labels).backward()
            for block, names in method.model.candidate_blocks.items():
                expected[block] += sum(float(method.parameters[n].grad.square().sum()) for n in names)
        scores, stats = method._probe(0, loader, 0)
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(expected), rtol=1e-6, atol=1e-6)
        assert_state(self, before, method.trainable_state())
        self.assertEqual(method.steps, {0: 0})
        self.assertEqual(stats['images'], 3)
        self.assertTrue(all(p.grad is None for p in method.parameters.values()))

    def test_contributor_weighting_and_union_broadcast_including_other_clients_blocks(self):
        args = args_for()
        sizes = {0: 2, 1: 3, 2: 1}
        method = build_federated_method(args, sizes, model_for(args))
        loaders = loaders_for(sizes)
        with patch('alg.CLIP.unified_selective.choose_layers', return_value=[[0], [1], [0]]):
            method.prepare_round(0, loaders)
        updates = {}
        for client, loader in loaders.items():
            method.client_train(client, loader, 0)
            updates[client] = method.trainable_state()
        method.aggregate()
        for block, names in method.model.candidate_blocks.items():
            contributors = [0, 2] if block == 0 else [1]
            for name in names:
                expected = sum(updates[c][name] * sizes[c] / sum(sizes[i] for i in contributors) for c in contributors)
                torch.testing.assert_close(method.shared[name], expected)
        for client in sizes:
            method.personal_model(client)
            assert_state(self, method.shared, method.trainable_state())
        self.assertFalse(method.has_private)
        for client, (up, down) in method.payloads().items():
            self.assertEqual(up, method._count(method.selected[client]) * 4 + 2 * 4)
            self.assertEqual(down, method._count(method.parameters) * 4 + 3 * 8)

    def test_ast_selection_restores_pretrained_and_uses_uncorrected_moments(self):
        args = args_for('clipast')
        method = build_federated_method(args, {0: 2, 1: 2}, model_for(args))
        loaders = loaders_for({0: 2, 1: 2})
        before = copy.deepcopy(method.shared)
        images, labels = next(iter(loaders[0]))
        method.model.training_objective(images, labels)[0].backward()
        expected = {n: float((1 / ((p.grad.square() * .001).sqrt() + 1e-4)).mean())
                    for n, p in method.parameters.items()}
        method.prepare_round(0, loaders)
        assert_state(self, before, method.trainable_state())
        self.assertEqual(method.steps, {0: 0, 1: 0})
        self.assertEqual(method.selected[0], method.selected[1])
        self.assertEqual(len(method.selected[0]), 12)
        for block in method.model.candidate_blocks.values():
            self.assertEqual(len(set(block) & set(method.selected[0])), 6)
        for name, score in expected.items():
            self.assertAlmostEqual(method.selection_phase['client_scores'][0][name] / score, 1., places=5)
        for client, loader in loaders.items():
            method.client_train(client, loader, 0)
            for name, value in method.trainable_state().items():
                if name not in method.selected[client]:
                    torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        method.aggregate()
        self.assertEqual(method.selection_phase['formal_steps_after_selection'], {0: 0, 1: 0})
        self.assertEqual(method.teacher_images, {0: 4, 1: 4})
        first_payload = method.payloads()[0]
        method.prepare_round(1, loaders)
        for client, loader in loaders.items():
            stats = method.client_train(client, loader, 1)
            self.assertEqual(stats['optimizer']['moment_steps'], [1])
            self.assertLess(stats['lr_first'], args.lr)
        method.aggregate()
        self.assertEqual(first_payload[0] - method.payloads()[0][0], 32 * 4)
        self.assertEqual(first_payload[1] - method.payloads()[0][1], 12 * 8)

    def test_complete_entry_resume_and_selected_test_checkpoint_for_all_six_combinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            for backbone in ('biomedclip', 'openai_clip'):
                for name in SELECTIVE_METHODS:
                    args = args_for(name, backbone)
                    args.unseen = 5
                    root = Path(temporary) / backbone / name
                    args.output = root / 'full'
                    complete = main_clip.run_experiment(args, frame(), {'fixture': 'six_clients'}, {'fixture': backbone}, model_for)
                    expected = torch.load(args.output / 'last.pth', weights_only=False)['method']
                    args.output = root / 'resumed'
                    cls = UnifiedFedSPUCLIP if name == 'fedspu' else UnifiedSelectiveFederation
                    original = cls.client_train
                    def interrupt(self, client, loader, round_idx):
                        if round_idx == 1:
                            raise RuntimeError('planned interruption')
                        return original(self, client, loader, round_idx)
                    with patch.object(cls, 'client_train', interrupt), self.assertRaisesRegex(RuntimeError, 'planned'):
                        main_clip.run_experiment(args, frame(), {'fixture': 'six_clients'}, {'fixture': backbone}, model_for)
                    args.resume = True
                    resumed = main_clip.run_experiment(args, frame(), {'fixture': 'six_clients'}, {'fixture': backbone}, model_for)
                    actual = torch.load(args.output / 'last.pth', weights_only=False)['method']
                    assert_state(self, without_timing(expected), without_timing(actual))
                    self.assertNotIn(5, actual['steps'])
                    self.assertEqual(resumed['details']['U']['images'], 4)
                    for key in ('G', 'P', 'U', 'O', 'best_round', 'stopped_round'):
                        self.assertEqual(complete[key], resumed[key])
                    self.assertEqual(resumed['selection_metric'], 'P_val' if name == 'fedspu' else 'G_val')
                    if name != 'fedspu':
                        self.assertEqual(resumed['G'], resumed['P'])
                    self.assertEqual(resumed['efficiency_at_stop']['completed_rounds'], 3)
                    self.assertGreater(resumed['efficiency_at_stop']['trainable_parameters'], 0)
                    self.assertEqual(actual['optimizer_states'], {})

    def test_protocol_and_launcher_cover_36_folds_and_108_trials(self):
        tasks = make_plan(SimpleNamespace(method='selective', backbones='both', fold='all',
            output_root=Path('/tmp/unused'), data_root=Path('/tmp/data'), assets=Path('/tmp/assets'),
            python='python', seed=0, single_lr=False))
        self.assertEqual(len(tasks), 36)
        self.assertEqual(sum(row['trials'] for row in tasks), 108)
        for name in SELECTIVE_METHODS:
            args = main_clip.parse_args(['--alg', name])
            config = recipe(args)
            self.assertEqual(args.batch, 32)
            self.assertEqual((args.rounds, args.min_train_rounds, args.patience), (200, 50, 40))
            self.assertEqual(config['optimizer']['eps'], 1e-4)
            self.assertEqual(config['selective']['candidate_tensors'], 192)
            self.assertEqual(config['precision']['forward_backward'], 'fp32')
            self.assertEqual(config['schedule']['eta_min'], 0.)


if __name__ == '__main__':
    unittest.main()
