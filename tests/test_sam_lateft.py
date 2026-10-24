"""Late FT scope, real SAM gradient flow, FedFMS Adam recipe and resume protocol."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedavglateft_sam import FedAvgLateFTSAM
from network.SAM import sam_seg
from network.SAM.sam_selective import configure_late_ft
from network.SAM.segment_anything.modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_main import read_jsonl, run
from tools.sam.summarize_sam import METHOD_ORDER

ROOT = Path(__file__).resolve().parents[1]


def small_segmenter():
    def build(checkpoint=None):
        return Sam(
            image_encoder=ImageEncoderViT(img_size=64, patch_size=16, embed_dim=32, depth=12,
                                          num_heads=2, mlp_ratio=2, out_chans=32, use_rel_pos=True,
                                          window_size=3, global_attn_indexes=[2, 5, 8, 11]),
            prompt_encoder=PromptEncoder(embed_dim=32, image_embedding_size=(4, 4),
                                         input_image_size=(64, 64), mask_in_chans=8),
            mask_decoder=MaskDecoder(transformer_dim=32,
                                     transformer=TwoWayTransformer(depth=2, embedding_dim=32,
                                                                   num_heads=4, mlp_dim=64)))
    with patch.dict(sam_seg.sam_model_registry, {'vit_b': build}):
        return sam_seg.SAMSegmenter(None)


def run_lateft(save_path, *extra):
    with patch.object(FedAvgLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
        return run(save_path, '--alg', 'fedavglateft_sam', *extra)


class LateFTNetworkTests(unittest.TestCase):
    def test_scope_and_full_size_parameter_budget(self):
        with torch.device('meta'):
            model = sam_seg.SAMSegmenter(None)
            for k, count in ((1, 11_029_866), (3, 25_212_522), (6, 46_499_306)):
                configure_late_ft(model, k)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
                for name, p in model.named_parameters():
                    expected = (name.startswith('head.')
                                or (name.startswith('mask_decoder.') and not name.startswith('mask_decoder.iou_prediction_head.'))
                                or (name.startswith('image_encoder.blocks.') and int(name.split('.')[2]) >= 12 - k))
                    self.assertEqual(p.requires_grad, expected, name)
            self.assertEqual(model.reference_params, 93_735_472)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 93_735_482)
        for k in (0, 13, 1.5, True):
            with self.assertRaises(ValueError):
                configure_late_ft(model, k)

    def test_selection_preserves_forward_and_parameter_names(self):
        torch.manual_seed(7)
        original = small_segmenter().eval()
        selected = configure_late_ft(copy.deepcopy(original)).eval()
        self.assertEqual(list(original.state_dict()), list(selected.state_dict()))
        images = torch.rand(4, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(selected(images), original(images), rtol=0, atol=0)

    def test_zero_prompts_frozen_prefix_and_gradients_through_frozen_neck(self):
        torch.manual_seed(5)
        model = configure_late_ft(small_segmenter()).train()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        grad_flags, handles = {}, []
        for i, block in enumerate(model.image_encoder.blocks):
            handles.append(block.register_forward_hook(
                lambda m, args, out, i=i: grad_flags.__setitem__(i, out.requires_grad)))
        handles.append(model.image_encoder.neck.register_forward_hook(
            lambda m, args, out: grad_flags.__setitem__('neck', out.requires_grad)))
        images, labels = torch.rand(4, 3, 64, 64), torch.randint(0, 2, (4, 2, 16, 16)).float()
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        with patch.object(model.prompt_encoder, 'forward', wraps=model.prompt_encoder.forward) as prompt:
            outputs = model(images)
            prompt.assert_called_once_with(points=None, boxes=None, masks=None)
        self.assertEqual(tuple(outputs.shape), (4, 2, 16, 16))
        nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.]))(outputs, labels).backward()
        self.assertEqual([grad_flags[i] for i in range(12)], [False] * 6 + [True] * 6)
        self.assertTrue(grad_flags['neck'])
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            else:
                self.assertIsNone(param.grad, name)
        optimizer.step()
        changed = {n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])}
        self.assertEqual({int(n.split('.')[2]) for n in changed if n.startswith('image_encoder.')}, set(range(6, 12)))
        self.assertTrue(any(n.startswith('mask_decoder.') for n in changed))
        self.assertTrue(any(n.startswith('head.') for n in changed))
        for name, p in model.named_parameters():
            if not p.requires_grad:
                torch.testing.assert_close(p.detach(), before[name], rtol=0, atol=0)
        for handle in handles:
            handle.remove()


class LateFTFederationTests(unittest.TestCase):
    def test_client_adam_persistence_and_sample_weighted_aggregation(self):
        torch.manual_seed(1)
        args = _legacy_args(['--alg', 'fedavglateft_sam', '--device', 'cpu'])
        with patch.object(FedAvgLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
            method = FedAvgLateFTSAM(args, {0: 2, 1: 6})
        models = {c: copy.deepcopy(method.model) for c in (0, 1)}
        optimizers = {c: torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-4,
                                        betas=(.9, .999), eps=1e-8, weight_decay=0)
                      for c, m in models.items()}
        loaders = {c: DataLoader(tiny_dataset(n, c), batch_size=2) for c, n in ((0, 2), (1, 6))}
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.]))
        for r in range(3):
            updates = {}
            for c in (0, 1):
                with torch.no_grad():
                    for name, param in models[c].named_parameters():
                        if param.requires_grad:
                            param.copy_(method.global_state[name])
                for x, y in loaders[c]:
                    optimizers[c].zero_grad(set_to_none=True)
                    loss_fn(models[c](x), y).backward()
                    optimizers[c].step()
                updates[c] = {n: p.detach().clone() for n, p in models[c].named_parameters() if p.requires_grad}
                method.client_train(c, loaders[c], r)
                for state in method.optimizer_states[c]['state'].values():
                    self.assertEqual(int(state['step']), (r + 1) * len(loaders[c]))
                    self.assertTrue(all(not torch.is_tensor(v) or v.device.type == 'cpu' for v in state.values()))
            method.server_aggre()
            for name, value in method.global_state.items():
                torch.testing.assert_close(value, .25 * updates[0][name] + .75 * updates[1][name], rtol=1e-6, atol=1e-8)
        self.assertFalse(method.has_private_params)
        self.assertIs(method.personal_model(0), method.global_model())
        nbytes = sum(p.numel() * p.element_size() for p in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {0: (nbytes, nbytes), 1: (nbytes, nbytes)})

    def test_recipe_fingerprint_and_checkpoint_scope(self):
        args = _legacy_args(['--alg', 'fedavglateft_sam', '--device', 'cpu'])
        self.assertEqual((args.lr, args.weight_decay, args.lateft_last_k, args.lateft_pos_weight), (1e-4, 0., 6, 2.))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedavglateft_sam')
        for flag, value in (('--lateft_last_k', '3'), ('--lateft_pos_weight', '1')):
            changed = _legacy_args(['--alg', 'fedavglateft_sam', flag, value])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 0), main_sam.experiment_fingerprint(changed, 0))
        base = _legacy_args(['--alg', 'fedavg_sam'])
        unchanged = _legacy_args(['--alg', 'fedavg_sam', '--lateft_last_k', '3'])
        self.assertEqual(main_sam.experiment_fingerprint(base, 0), main_sam.experiment_fingerprint(unchanged, 0))
        with patch.object(FedAvgLateFTSAM, 'build_model', lambda self, args: TinySegmenter()):
            method = FedAvgLateFTSAM(args, {0: 2})
        bad = copy.deepcopy(method.state_dict())
        bad['lateft_contract']['last_k'] = 3
        with self.assertRaisesRegex(ValueError, 'parameter scope'):
            method.load_state_dict(bad)
        bad = copy.deepcopy(method.state_dict())
        bad['global_state']['prompt_encoder.weight'] = torch.zeros(2, 2)
        with self.assertRaisesRegex(ValueError, 'parameter keys'):
            method.load_state_dict(bad)

    def test_strict_best_validation_and_minimum_fifty_rounds(self):
        evaluations = []

        def evaluate(method, *unused):
            i = len(evaluations)
            x = [.5, .5004][i] if i < 2 else .49 - .01 * i
            g, u = .2 + .01 * i, .9 - .02 * i
            metrics = {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': g, 'A_P': g, 'A_U': u,
                       'O_bar': (2 * g + u) / 3,
                       'details': {k: {} for k in ('G_val', 'P_val', 'G_test', 'P_test', 'U')}}
            evaluations.append(metrics)
            return metrics

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', evaluate):
            prefix, result = run_lateft(tmp)
            self.assertEqual((result['best_round'], result['stopped_round']), (10, 50))
            self.assertEqual(len(evaluations), 10)
            for key in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar'):
                self.assertEqual(result[key], evaluations[1][key])
            best = torch.load(prefix + '.pth', weights_only=False)
            last = torch.load(prefix + '_last.pth', weights_only=False)
            self.assertEqual((best['round'], last['round']), (10, 50))
            self.assertIn('optimizer_states', last['method'])
            self.assertEqual(last['method']['lateft_contract']['last_k'], 6)

    def test_resume_restores_adam_and_best_checkpoint(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run_lateft(os.path.join(tmp, 'full'), *common)
            original = FedAvgLateFTSAM.client_train

            def crash(self, client, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client, loader, round_idx)

            with patch.object(FedAvgLateFTSAM, 'client_train', crash):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_lateft(os.path.join(tmp, 'crash'), *common)
            resumed_prefix, resumed = run_lateft(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(full, resumed)
            self.assertEqual([r['loss'] for r in read_jsonl(full_prefix + '_rounds.jsonl')],
                             [r['loss'] for r in read_jsonl(resumed_prefix + '_rounds.jsonl')])
            a = torch.load(full_prefix + '_last.pth', weights_only=False)['method']
            b = torch.load(resumed_prefix + '_last.pth', weights_only=False)['method']
            self.assertEqual(a['lateft_contract'], b['lateft_contract'])
            for n, v in a['global_state'].items():
                torch.testing.assert_close(v, b['global_state'][n], rtol=0, atol=0)
            for c, state in a['optimizer_states'].items():
                for p, values in state['state'].items():
                    for k, v in values.items():
                        torch.testing.assert_close(v, b['optimizer_states'][c]['state'][p][k], rtol=0, atol=0)

    def test_launcher_and_summary_registration(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        out = subprocess.run(['bash', 'run_sam_benchmark.sh', '4,5,6,7', 'fedavglateft_sam', 'all'],
                             cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
        plans = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([p['fold'] for p in plans], list(range(7)))
        for plan in plans:
            cmd = ' '.join(plan['command'])
            for flag in ('--lateft_last_k 6', '--lateft_pos_weight 2', '--batch 4', '--lr 1e-4',
                         '--weight_decay 0', '--eval_every 1', '--patience 40', '--min_train_rounds 50'):
                self.assertIn(flag, cmd)
        self.assertEqual(dict(METHOD_ORDER)['fedavglateft_sam'], 'FedAvg＋Late FT–SAM†')



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
