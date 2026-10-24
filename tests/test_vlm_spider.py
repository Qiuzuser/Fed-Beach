"""SPIDER source equations, original parameter scope, FedAvg and exact resume."""
import copy
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch._dynamo  # initialize once, outside the sys.modules fixture patches
from torch import nn

from alg.VLM.spider_vlm import spider_vlm, spider_config, lr_scale
from network.VLM.spider_vlm import importance, selection_mask, SpiderAdamW
from network.VLM.selective_vlm import block_index, is_projector
from tests.test_vlm_selective_layer import TinySelective, loaders, llava_med
from tests.test_vlm_fedsalora import cli_args
from util.vlm.evaluation import _last_ckpt, _fingerprint, save_vlm_checkpoint, load_vlm_resume


def make_algorithm(dtype=torch.float32):
    args = cli_args(['--alg', 'spider_vlm'])
    args.n_clients, args.train_sample_counts, args.iters = 2, [2, 6], 3
    torch.manual_seed(43)
    model = TinySelective(dtype)
    model.mode = 'spider'
    model._apply_mode('spider', 8, 16.)
    with patch.dict(sys.modules, {'network.VLM.llava_med': llava_med}), \
            patch.object(llava_med, 'build_llava_med', return_value=model), \
            patch('torch.cuda.device_count', return_value=1):
        alg = spider_vlm(args)
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    alg.early_stop_ref = .4
    return alg


def run_round(alg, data, r):
    alg.prepare_round(r, data)
    for cid in range(2):
        alg.client_train(cid, data[cid], r)
    alg.server_aggre()


class SpiderTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_source_normalization_mask_rescale_and_degenerate_norms(self):
        values = torch.tensor([-1., 2., 5., -7.])
        expected = ((values.abs() - values.abs().mean()) / values.abs().std()).sigmoid()
        torch.testing.assert_close(importance(values), expected, rtol=0, atol=0)
        g, i = torch.tensor([.8, .9, .1, .3]), torch.tensor([.7, .2, .2, .3])
        mask = selection_mask(i, g)
        raw = torch.tensor([.8/1.5, .9/1.1])
        torch.testing.assert_close(mask[:2], (raw / raw.mean()).clamp(max=1))
        self.assertEqual(mask[2:].tolist(), [0., 0.])
        for value, result in [(torch.zeros(4), 0.), (torch.ones(4), .5), (torch.tensor([3.]), .5)]:
            torch.testing.assert_close(importance(value), torch.full_like(value, result))
        with self.assertRaises(FloatingPointError):
            importance(torch.tensor([float('nan')]))

    def test_multistep_adam_then_blend_matches_released_formula_and_signed_sum(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = nn.Module()
            model.hf_model = nn.Module()
            model.hf_model.register_parameter('weight', nn.Parameter(torch.tensor([.5, 1., -2., 4.], dtype=dtype)))
            anchor = model.hf_model.weight.detach().float().clone()
            actual = SpiderAdamW(model, {'weight': anchor}, lr=.02, weight_decay=.1, max_grad_norm=1.)
            reference = nn.Parameter(anchor.clone())
            opt = torch.optim.AdamW([reference], lr=.02, weight_decay=.1)
            accumulated = torch.zeros(4)
            for grad in ([2., -4., 1., 3.], [-3., 4., -2., -1.], [1., -1., 3., 2.]):
                gradient = torch.tensor(grad, dtype=dtype)
                model.hf_model.weight.grad = gradient.clone()
                reference.grad = gradient.float().clone()
                torch.nn.utils.clip_grad_norm_([reference], 1.)
                accumulated += reference.grad
                opt.step()
                # Independent transcription of the source, including its final rescale.
                rank = lambda t: ((t.abs() - t.abs().mean()) / t.abs().std()).sigmoid()
                g, i = rank(accumulated), rank(anchor)
                m = torch.where(i < g, g / (i + g), 0.)
                if (m != 0).any():
                    m = (m / m[m != 0].mean()).clamp(max=1.)
                with torch.no_grad():
                    reference.copy_(anchor * (1-m) + reference * m)
                actual.step()
                torch.testing.assert_close(actual.grad_sums['weight'], accumulated, rtol=0, atol=0)
                torch.testing.assert_close(actual.masters['weight'], reference, rtol=0, atol=0)
                torch.testing.assert_close(model.hf_model.weight, reference.to(dtype), rtol=0, atol=0)
                torch.testing.assert_close(actual.anchor['weight'], anchor, rtol=0, atol=0)
                self.assertEqual(actual.optimizer.state[actual.masters['weight']]['exp_avg'].dtype, torch.float32)

    def test_last_two_blocks_and_full_projector_only_gradients_and_updates(self):
        for dtype in (torch.float32, torch.bfloat16):
            alg = make_algorithm(dtype)
            # Amplify updates only for this scope test so BF16 rounding does not
            # hide a correctly connected small projector gradient.
            alg.args.lr, alg.args.spider_projector_lr = .02, .01
            model = alg.gpu_models[0]
            before = copy.deepcopy(model.hf_model.state_dict())
            expected = {n for n, p in model.hf_model.named_parameters()
                        if block_index(n) in (2, 3) or is_projector(n)}
            self.assertEqual(set(alg.server_adapter), expected)
            self.assertTrue(any('layernorm' in n for n in expected))
            observed = set()
            handles = [p.register_hook(lambda grad, n=n: observed.add(n))
                       for n, p in model.hf_model.named_parameters() if p.requires_grad]
            run_round(alg, loaders(dtype), 0)
            for handle in handles:
                handle.remove()
            self.assertEqual(observed, expected)
            changed = {n for n, p in model.hf_model.named_parameters() if not torch.equal(before[n], p)}
            self.assertTrue(changed <= expected)
            self.assertTrue(any(is_projector(n) for n in changed))
            self.assertTrue(any(block_index(n) == 2 for n in changed))
            self.assertTrue(any(block_index(n) == 3 for n in changed))
            self.assertFalse(model.hf_model.model.vision_tower.training)
            self.assertEqual([b.training for b in model.hf_model.model.layers], [False, False, True, True])
            for key in alg.pretrained_anchor:
                torch.testing.assert_close(alg.pretrained_anchor[key], before[key], rtol=0, atol=0)

    def test_sample_weighted_dense_fedavg_broadcast_and_communication(self):
        alg = make_algorithm(torch.bfloat16)
        data = loaders(torch.bfloat16)
        alg.prepare_round(0, data)
        for cid in range(2):
            alg.client_train(cid, data[cid], 0)
        local = copy.deepcopy(alg.client_adapters)
        size = alg._state_bytes(alg.server_adapter)
        alg.server_aggre()
        for key, actual in alg.server_adapter.items():
            expected = (local[0][key].float() * .25 + local[1][key].float() * .75).bfloat16()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for cid in range(2):
                torch.testing.assert_close(actual, alg.client_adapters[cid][key], rtol=0, atol=0)
        self.assertEqual(alg.efficiency_snapshot()['communication_bytes'], 4 * size)
        self.assertEqual(alg.parameter_metrics()['private_params'], 0)
        def evaluate(model, *a, **kw):
            for key, value in model.trainable_state_dict().items():
                torch.testing.assert_close(value, alg.server_adapter[key], rtol=0, atol=0)
            return 0., .5
        with patch('alg.VLM.base_vlm.eval_vlm', side_effect=evaluate):
            self.assertEqual(alg.server_eval([]), alg.client_eval(0, []))
        with self.assertRaises(ValueError):
            alg.server_aggre()

    def test_round_boundary_resume_fp32_bf16_and_anchor_integrity(self):
        for dtype in (torch.float32, torch.bfloat16):
            alg = make_algorithm(dtype)
            data = loaders(dtype)
            run_round(alg, data, 0)
            with tempfile.TemporaryDirectory() as tmp:
                path = str(Path(tmp) / 'spider.pth')
                save_vlm_checkpoint(alg, _last_ckpt(path), dict(completed_round=1,
                                    efficiency=alg.efficiency_state_dict()))
                run_round(alg, data, 1)
                run_round(alg, data, 2)
                resumed = make_algorithm(dtype)
                self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
                run_round(resumed, data, 1)
                run_round(resumed, data, 2)
                for key in alg.server_adapter:
                    torch.testing.assert_close(alg.server_adapter[key], resumed.server_adapter[key], rtol=0, atol=0)
                self.assertEqual(alg.round_record(), resumed.round_record())
                bad = copy.deepcopy(alg.training_state_dict())
                next(iter(bad['anchor'].values())).add_(1)
                with self.assertRaises(ValueError):
                    resumed.load_training_state_dict(bad)
                resumed.args.spider_projector_lr *= 2
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    load_vlm_resume(resumed, path)

    def test_official_defaults_schedule_and_recipe_fingerprint(self):
        args = cli_args(['--alg', 'spider_vlm'])
        self.assertEqual((args.lr, args.spider_projector_lr, args.spider_layers), (2e-4, 2e-5, 2))
        self.assertEqual((args.warmup_ratio, args.weight_decay, args.spider_scheduler), (0., 0., 'linear'))
        self.assertEqual([lr_scale(s, 10, 0, 'linear') for s in (0, 5, 10)], [1., .5, 0.])
        self.assertEqual(lr_scale(1, 10, 2, 'linear'), .5)
        before = _fingerprint(args)
        args.spider_layers = 3
        self.assertNotEqual(before, _fingerprint(args))
        self.assertIn('signed clipped sum', spider_config(args)['gradients'])


if __name__ == '__main__':
    unittest.main()
