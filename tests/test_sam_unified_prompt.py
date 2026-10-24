"""Unified Prompt behavior: gradients, paired initialization, state and routing."""
import contextlib
import copy
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.algs_sam import get_algorithm_class
from alg.SAM.fedpgp_sam import is_private, pgp_contrastive
from alg.SAM.trip_sam import trip_anchor
from network.SAM import sam_seg
from network.SAM.sam_pgp import pop_mask_tokens, set_prompt_mode
from network.SAM.sam_trip import pop_trip_outputs
from tests.test_sam_components import tiny_sam
from tests.test_sam_fedsav2 import assert_nested
from tools.sam.summarize_sam import _check_training_protocols
from util.sam.protocol import PROMPT_METHODS, PROMPT_VERSION, apply_selection, training_metadata

ROOT = Path(__file__).resolve().parents[1]


def args_for(algorithm, *extra):
    args = main_sam.parse_args(['--dataset', 'nuclei', '--alg', algorithm,
                                '--device', 'cpu', '--num_workers', '0', *extra])
    args.sam_checkpoint = None
    return args


def make_method(algorithm, tiny=True, **overrides):
    args = args_for(algorithm)
    for key, value in overrides.items():
        setattr(args, key, value)
    torch.manual_seed(0)
    context = patch.dict(sam_seg.sam_model_registry, {'vit_b': tiny_sam}) if tiny else contextlib.nullcontext()
    with context:
        return get_algorithm_class(algorithm)(args, {0: 1, 1: 3})


def images_labels(n, seed=3):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, 1024, 1024, generator=generator)
    labels = (torch.rand(n, 1, 256, 256, generator=generator) > .7).float()
    return images, labels


class UnifiedPromptTests(unittest.TestCase):
    def test_defaults_criteria_and_legacy_identity(self):
        for alg in PROMPT_METHODS:
            args = args_for(alg)
            self.assertEqual((args.lr, args.weight_decay, args.prompt_dropout, args.warmup_rounds),
                             (1e-4, 0., 0., 0))
            self.assertEqual((args.prompt_tokens, args.decoder_prompt_tokens), (8, 8))
            self.assertEqual(training_metadata(args)['prompt']['version'], PROMPT_VERSION)
            metrics = apply_selection(dict(G_val=.3, P_val=.8, A_U=999.), args)
            self.assertEqual(metrics['X_val'], .8 if alg == 'fedpgp_sam' else .3)
            legacy = main_sam.parse_args(['--recipe', 'legacy', '--alg', alg])
            args.sam_checkpoint = legacy.sam_checkpoint
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 0),
                                main_sam.experiment_fingerprint(legacy, 0))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                args_for(alg, '--lr', '.01')

    def test_real_vit_b_counts_freezing_and_paired_prompts(self):
        shared = None
        head = None
        for alg, expected in zip(PROMPT_METHODS, (75781, 114085, 303109)):
            method = make_method(alg, tiny=False)
            model = method.model
            trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
            self.assertEqual(sum(p.numel() for p in trained.values()), expected)
            self.assertTrue(all('.prompt' in n or '.experts' in n or n.startswith('head.') for n in trained))
            self.assertTrue(all(not p.requires_grad for p in model.prompt_encoder.parameters()))
            decoder = model.mask_decoder.decoder
            self.assertFalse(decoder.iou_prediction_head.layers[0].weight.requires_grad)
            self.assertEqual(model.head.weight.shape, (1, 4, 1, 1))
            if head is None:
                head = copy.deepcopy(model.head.state_dict())
            else:
                assert_nested(self, head, model.head.state_dict())
            if alg == 'fedvpt_sam':
                shared = [b.prompt.detach().clone() for b in model.image_encoder.blocks]
                shared.append(model.mask_decoder.prompt.detach().clone())
                values = torch.cat([p.flatten() for p in shared])
                self.assertAlmostEqual(float(values.std()), .02, delta=.0005)
                self.assertTrue(all(b.prompt_dropout.p == 0 for b in model.image_encoder.blocks))
            elif alg == 'fedpgp_sam':
                prompts = [b.prompt for b in model.image_encoder.blocks] + [model.mask_decoder.prompt]
                assert_nested(self, shared, [p.sigma for p in prompts])
                for p in prompts:
                    self.assertEqual(p.U.shape, (8, 4))
                    self.assertEqual(p.V.shape, (4, p.sigma.shape[-1]))
                    self.assertGreater(torch.count_nonzero(p.U @ p.V).item(), 0)
                self.assertEqual(sum(p.numel() for n, p in trained.items() if is_private(n)), 38304)
            else:
                self.assertEqual(model.mask_decoder.experts.shape, (4, 8, 256))
                self.assertTrue(all(b.experts.shape == (4, 8, 768) for b in model.image_encoder.blocks))
                experts = model.mask_decoder.experts
                untouched = experts[1:].detach().clone()
                with torch.no_grad():
                    experts[0].add_(3)
                torch.testing.assert_close(experts[1:], untouched, rtol=0, atol=0)
                self.assertFalse(model.route_keys.requires_grad)
                torch.testing.assert_close(model.route_keys @ model.route_keys.T, torch.eye(4),
                                           rtol=1e-5, atol=1e-6)
            del model, method
            gc.collect()

    def test_persistent_adam_matches_independent_clients_and_restores(self):
        loaders = {cid: DataLoader(TensorDataset(*images_labels(n, seed=9+cid)), batch_size=2)
                   for cid, n in ((0, 1), (1, 3))}
        for alg in PROMPT_METHODS:
            with self.subTest(algorithm=alg):
                method = make_method(alg)
                refs = {cid: make_method(alg) for cid in loaders}
                optimizers = {cid: ref.make_optimizer() for cid, ref in refs.items()}
                for opt in optimizers.values():
                    self.assertIs(type(opt), torch.optim.Adam)
                    self.assertEqual((opt.defaults['lr'], opt.defaults['eps'], opt.defaults['betas'],
                                      opt.defaults['weight_decay']), (1e-4, 1e-8, (.9, .999), 0.))
                for rnd in range(3):
                    for cid, loader in loaders.items():
                        ref = refs[cid]
                        ref._load(method.global_state)
                        ref.model.train()
                        for step, (images, labels) in enumerate(loader):
                            ref.train_step(images, labels, optimizers[cid], rnd, step, len(loader))
                        other_before = copy.deepcopy(method.optimizer_states.get(1-cid))
                        method.client_train(cid, loader, rnd)
                        assert_nested(self, other_before, method.optimizer_states.get(1-cid))
                        assert_nested(self, optimizers[cid].state_dict(), method.optimizer_states[cid])
                        assert_nested(self, ref._trainable_state(), method._trainable_state())
                        self.assertEqual(optimizers[cid].param_groups[0]['lr'], 1e-4)
                    method.server_aggre()
                    if rnd == 1:
                        buffer = io.BytesIO()
                        torch.save(method.state_dict(), buffer)
                        buffer.seek(0)
                        restored = make_method(alg)
                        restored.load_state_dict(torch.load(buffer, weights_only=False))
                        assert_nested(self, method.state_dict(), restored.state_dict())
                        method = restored
                for cid, expected in ((0, 3), (1, 6)):
                    self.assertEqual({int(s['step']) for s in method.optimizer_states[cid]['state'].values()},
                                     {expected})
                self.assertTrue(all('head.' in n or not is_private(n) for n in method.global_state))

    def test_pgp_weighted_bce_and_staged_gradient_equal_joint_objective(self):
        method = make_method('fedpgp_sam')
        model = method.model.train()
        images, labels = images_labels(1)
        params = [p for p in model.parameters() if p.requires_grad]

        class NoStep:
            param_groups = []

            def zero_grad(self, set_to_none=True):
                model.zero_grad(set_to_none=set_to_none)

            def step(self):
                pass

        got_loss = method.train_step(images, labels, NoStep(), 0, 0, 1)
        got_gradients = [p.grad.clone() for p in params]
        model.zero_grad(set_to_none=True)
        set_prompt_mode(model, 'none')
        with torch.no_grad():
            model(images)
            h0 = pop_mask_tokens(model)
        set_prompt_mode(model, 'global')
        model(images)
        hg = pop_mask_tokens(model)
        set_prompt_mode(model, 'personal')
        logits = model(images)
        hp = pop_mask_tokens(model)
        expected = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(2.))
        expected = expected + pgp_contrastive(h0, hg, hp, .5)[0]
        expected.backward()
        self.assertAlmostEqual(got_loss, expected.item(), places=5)
        for got, param in zip(got_gradients, params):
            torch.testing.assert_close(got, param.grad, rtol=1e-4, atol=1e-8)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

    def test_trip_anchor_is_unweighted_kl_teacher_stops_gradient(self):
        student = torch.randn(2, 4, 3, 3, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        soft_bce, kl = trip_anchor(student, teacher)
        target = teacher.detach().sigmoid()
        explicit = (target * (F.logsigmoid(teacher.detach()) - F.logsigmoid(student))
                    + (1-target) * (F.logsigmoid(-teacher.detach()) - F.logsigmoid(-student))).mean()
        torch.testing.assert_close(kl, explicit, rtol=1e-5, atol=1e-7)
        soft_bce.backward(retain_graph=True)
        from_bce = student.grad.clone()
        student.grad = None
        explicit.backward()
        torch.testing.assert_close(student.grad, from_bce, rtol=1e-5, atol=1e-8)
        self.assertIsNone(teacher.grad)

    def test_trip_teacher_uses_matching_normalization_and_original_masks(self):
        for normalization in ('sam', 'medsam'):
            method = make_method('trip_sam', input_normalization=normalization)
            model = method.model.train()
            images, _ = images_labels(1)
            with torch.no_grad():
                model(images)
                _, teacher = pop_trip_outputs(model)
                # Reconstruct the frozen, unprompted backbone path from the same weights.
                x = model._embed(model.input_normalizer(images))
                for block in model.image_encoder.blocks:
                    x = block.block(x)
                expected = model._decode(model.image_encoder.neck(x.permute(0, 3, 1, 2)))
            torch.testing.assert_close(teacher, expected, rtol=0, atol=0)
            self.assertFalse(teacher.requires_grad)
            self.assertEqual(teacher.shape, (1, 4, 256, 256))

    def test_trip_restores_keys_config_and_discards_stale_routes(self):
        method = make_method('trip_sam')
        state = copy.deepcopy(method.state_dict())
        with torch.no_grad():
            method.model.route_keys.copy_(method.model.route_keys.flip(0))
        method.model._routes['stale'] = (1., 0., 0., 0.)
        method.model._teachers['stale'] = torch.zeros(4, 2, 2)
        method.load_state_dict(state)
        assert_nested(self, state, method.state_dict())
        self.assertFalse(method.model._routes)
        self.assertFalse(method.model._teachers)
        incompatible = copy.deepcopy(state)
        incompatible['routing']['config']['capacity_train'] = 2.
        with self.assertRaisesRegex(ValueError, 'routing configuration'):
            method.load_state_dict(incompatible)

    def test_prompt_launcher_has_42_unique_correct_tasks(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        for key in ('SAM_SAVE_DIR', 'SAM_SELECTION_POLICY', 'SAM_INPUT_NORMALIZATION', 'SAM_RECIPE'):
            env.pop(key, None)
        plans = []
        for script in ('run_sam_benchmark.sh', 'run_medsam_benchmark.sh'):
            proc = subprocess.run(['bash', script, '1,3', 'prompt', 'all'], cwd=ROOT,
                                  env=env, capture_output=True, text=True, check=True)
            plans.extend(json.loads(line) for line in proc.stdout.splitlines())
        self.assertEqual(len(plans), 42)
        self.assertEqual(len({p['log'] for p in plans}), 42)
        for plan in plans:
            args = main_sam.parse_args(plan['command'][3:])
            self.assertIn(args.alg, PROMPT_METHODS)
            self.assertEqual(training_metadata(args)['prompt']['effective_tokens'], 8)
            self.assertEqual((args.iters, args.batch, args.eval_every, args.patience, args.min_train_rounds),
                             (200, 4, 1, 40, 50))
            self.assertEqual(args.selection_policy, 'objective')

    def test_summary_rejects_previous_unified_prompt_recipe(self):
        current = {'alg': 'fedvpt_sam', 'training_protocol': training_metadata(args_for('fedvpt_sam'))}
        old = copy.deepcopy(current)
        del old['training_protocol']['prompt']
        with self.assertRaisesRegex(ValueError, 'Prompt recipe versions'):
            _check_training_protocols([old, current])
        # Different declared objectives remain comparable within this protocol.
        _check_training_protocols([current, {'alg': 'fedpgp_sam',
                                            'training_protocol': training_metadata(args_for('fedpgp_sam'))}])


if __name__ == '__main__':
    unittest.main()
