"""SAM TRIP-SAM† 的 CPU 回归测试：每张图一组 prompt 的注意力、专家与可训练范围、无参数路由（与直接调用
共享路由函数一致、按图独立、训练/推理容量、缓存）、教师即冻结零提示 SAM、去偏项与官方公式、AdamW 与逐轮衰减、
样本加权聚合、主循环的选模早停与续训；不需要 GPU 或 SAM 权重。"""

import ast
import copy
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.trip_sam import LOSS_COMPONENTS, TRIPSAM, trip_anchor
from network.SAM import sam_seg
from network.SAM.sam_trip import TRIPBlock, image_fingerprints, inject_sam_trip, pop_trip_outputs
from network.SAM.sam_vpt import prompted_attention, prompted_block_forward
from network.common.trip_routing import cluster_tokens, match_experts
from tests.test_sam_components import TinySegmenter
from tests.test_sam_lora import tiny_segmenter
from tests.test_sam_main import check_best_checkpoint_and_early_stop, read_jsonl, run

ROOT = Path(__file__).resolve().parents[1]

def tiny_images(n=2, seed=1):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, 1024, 1024, generator=generator)
    labels = (torch.rand(n, 2, 256, 256, generator=generator) > 0.5).float()
    return images, labels


def tiny_trip(init_seed=0, **overrides):
    """缩小的 SAM 加 TRIP：每组 4 个 token 分给 2 个专家；init_seed 是全局随机状态，seed 是路由 seed。"""
    torch.manual_seed(init_seed)
    options = dict(prompt_tokens=4, decoder_prompt_tokens=4, experts=2, capacity_train=1., capacity_infer=2.,
                   seed=0)
    options.update(overrides)
    return inject_sam_trip(tiny_segmenter(), **options)


def reference_tokens(model, images):
    """不加 prompt 的冻结编码器最后一个 block 的输出。"""
    encoder = model.image_encoder
    x = encoder.patch_embed(images) + encoder.pos_embed
    for block in encoder.blocks:
        x = block.block(x)
    return x


class PerImagePromptTests(unittest.TestCase):
    def test_per_image_prompts_match_running_each_image_alone(self):
        torch.manual_seed(0)
        sam = tiny_segmenter().eval()
        x = torch.randn(2, 64, 64, 32)
        prompts = torch.randn(2, 3, 32)
        with torch.no_grad():
            for blk in sam.image_encoder.blocks:   # 第 0 层为窗口注意力，第 1 层为全局注意力
                batched = prompted_block_forward(blk, x, prompts)
                for b in range(2):
                    torch.testing.assert_close(batched[b:b + 1], prompted_block_forward(blk, x[b:b + 1], prompts[b]),
                                               rtol=1e-5, atol=1e-5)
            # 共享一组 prompt 时，(n, C) 与 (1, n, C) 的写法逐元素相同
            attn = sam.image_encoder.blocks[1].attn
            torch.testing.assert_close(prompted_attention(attn, x, prompts[0]),
                                       prompted_attention(attn, x, prompts[:1]), rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'prompt groups'):
                prompted_attention(attn, x, torch.randn(3, 3, 32))


OFFICIAL_ROUTING = ROOT / 'archive/reference/SAM/code/Prompt/TRIP/utils/generate_weights_multi.py'


class OfficialRoutingTests(unittest.TestCase):
    def test_clustering_matches_official_functions(self):
        if not OFFICIAL_ROUTING.exists():
            self.skipTest('official TRIP checkout not present')
        with warnings.catch_warnings():   # 官方源码的 argparse 默认值里有 Windows 路径
            warnings.simplefilter('ignore', SyntaxWarning)
            tree = ast.parse(OFFICIAL_ROUTING.read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        names = ['initialize_farthest_point', 'capacity_constrained_assignment', 'balanced_kmeans_lagrangian']
        env = {'torch': torch}
        exec(compile(ast.Module(body=[functions[n] for n in names], type_ignores=[]), str(OFFICIAL_ROUTING), 'exec'),
             env)
        for seed in (0, 13, 42):
            tokens = torch.randn(64, 8, generator=torch.Generator().manual_seed(seed))
            for capacity in (1., 2.):
                actual = cluster_tokens(tokens, 4, capacity, seed=seed, device='cpu')
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    expected = env['balanced_kmeans_lagrangian'](tokens, capacity, 4, eta=1e-4)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)


class FingerprintTests(unittest.TestCase):
    def test_fingerprints_are_exact_and_independent_of_the_batch(self):
        images, _ = tiny_images(3)
        prints = image_fingerprints(images)
        self.assertEqual(len(set(prints)), 3)
        self.assertEqual(image_fingerprints(images[1:])[0], prints[1])
        self.assertEqual(image_fingerprints(images.clone()), prints)
        # 只改一个像素的最后一位（1 个 ulp），指纹就不同
        changed = images[:1].clone()
        changed[0, 2, 1023, 1023] = torch.nextafter(changed[0, 2, 1023, 1023], torch.tensor(2.))
        self.assertNotEqual(image_fingerprints(changed)[0], prints[0])


class TRIPModelTests(unittest.TestCase):
    def test_trainable_scope_keys_and_real_vit_b_count(self):
        model = tiny_trip()
        depth = len(model.image_encoder.blocks)
        expected = {f'image_encoder.blocks.{i}.experts' for i in range(depth)}
        expected |= {'mask_decoder.experts', 'head.weight', 'head.bias'}
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad}, expected)
        self.assertEqual(tuple(model.image_encoder.blocks[0].experts.shape), (2, 2, 32))
        self.assertEqual(tuple(model.mask_decoder.experts.shape), (2, 2, 256))
        self.assertAlmostEqual(float(model.mask_decoder.experts.detach().std()), 0.02, delta=0.004)
        # 路由键：固定、行正交，只由路由 seed 决定（与全局随机状态无关），不是可训练参数
        keys = model.route_keys
        torch.testing.assert_close(keys @ keys.t(), torch.eye(2), rtol=0, atol=1e-5)
        torch.testing.assert_close(tiny_trip(init_seed=5).route_keys, keys)
        self.assertFalse(torch.equal(tiny_trip(seed=1).route_keys, keys))
        with self.assertRaisesRegex(ValueError, 'split evenly'):
            inject_sam_trip(tiny_segmenter(), 6, 4, 4, 1., 2., seed=0)

        model = inject_sam_trip(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2), 8, 8, 4, 1., 2., seed=0)
        trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(sum(v for n, v in trainable.items() if n.startswith('image_encoder.')), 12 * 4 * 2 * 768)
        self.assertEqual(trainable['mask_decoder.experts'], 4 * 2 * 256)
        self.assertEqual(sum(trainable.values()), 75_786)
        self.assertEqual(tuple(model.route_keys.shape), (4, 768))
        self.assertEqual(model.reference_params, 93_735_472)

    def test_routing_teacher_mixture_and_cache(self):
        model = tiny_trip().train()
        images, _ = tiny_images()
        with torch.no_grad():
            tokens = reference_tokens(model, images)
        expected = {}
        for capacity in (1., 2.):
            rows = []
            for image_tokens in tokens:
                _, centroids, counts, _ = cluster_tokens(image_tokens.flatten(0, 1), 2, capacity, 0, 100)
                rows.append(match_experts(centroids, model.route_keys, counts))
            expected[capacity] = torch.stack(rows)

        captured = {}
        original = model.mask_decoder.decoder.predict_masks

        def capture(**kwargs):
            captured.setdefault('sparse', []).append(kwargs['sparse_prompt_embeddings'])
            return original(**kwargs)

        with torch.no_grad(), patch.object(model.mask_decoder.decoder, 'predict_masks', side_effect=capture):
            logits = model(images)
        masks, teacher = pop_trip_outputs(model)
        # 训练时用容量系数 1 的路由；教师就是冻结的零提示 SAM 的 4 个掩码（解码器不加 token）
        prints = image_fingerprints(images)
        torch.testing.assert_close(torch.tensor([model._routes[(p, 1.)] for p in prints]), expected[1.])
        self.assertEqual(captured['sparse'][0].shape, (2, 0, 256))
        with torch.no_grad():
            image_pe = model.prompt_encoder.get_dense_pe()
            sparse, dense = model.prompt_encoder(points=None, boxes=None, masks=None)
            embeddings = model.image_encoder.neck(tokens.permute(0, 3, 1, 2))
            frozen, _ = model.mask_decoder.decoder.predict_masks(
                image_embeddings=embeddings, image_pe=image_pe, sparse_prompt_embeddings=sparse.expand(2, -1, -1),
                dense_prompt_embeddings=dense.expand(2, -1, -1, -1))
        torch.testing.assert_close(teacher, frozen, rtol=1e-4, atol=1e-4)
        # 学生：每张图的解码器 prompt 是按本图权重混合的专家
        mixed = torch.einsum('bm,mld->bld', expected[1.], model.mask_decoder.experts.detach())
        torch.testing.assert_close(captured['sparse'][1], mixed)
        torch.testing.assert_close(logits, model.head(masks))

        # 第二次前向全部命中缓存：不再聚类，也不再跑不加 prompt 的编码器
        calls = []
        block_forward = TRIPBlock.forward

        def counting(self, x, weights=None):
            calls.append(weights is None)
            return block_forward(self, x, weights)

        with torch.no_grad(), patch.object(TRIPBlock, 'forward', counting), \
                patch('network.SAM.sam_trip.cluster_tokens', side_effect=AssertionError('re-clustered')):
            again = model(images)
        self.assertFalse(any(calls))
        torch.testing.assert_close(again, logits)
        torch.testing.assert_close(pop_trip_outputs(model)[1], teacher)

        # 推理：容量系数 2，没有教师；一张图的路由与它所在的 batch 无关
        model.eval()
        with torch.no_grad():
            model(images[1:])
            self.assertIsNone(pop_trip_outputs(model)[1])
            model(images)
        self.assertEqual(set(model._routes), {(p, c) for p in prints for c in (1., 2.)})
        # 这里两张图是各自单独算的路由，与成批算的 token 可能有极小的数值差，聚类边界上的个别 token 会换簇
        torch.testing.assert_close(torch.tensor([model._routes[(p, 2.)] for p in prints]), expected[2.],
                                   rtol=0, atol=1e-3)
        with torch.no_grad():
            torch.testing.assert_close(model(images)[1:], model(images[1:]), rtol=1e-4, atol=1e-4)
        pop_trip_outputs(model)
        with self.assertRaisesRegex(RuntimeError, 'no TRIP masks'):
            pop_trip_outputs(model)

    def test_gradients_reach_experts_and_head_only(self):
        model = tiny_trip().train()
        images, labels = tiny_images()
        logits = model(images)
        masks, teacher = pop_trip_outputs(model)
        loss = F.binary_cross_entropy_with_logits(logits, labels) + trip_anchor(masks, teacher)[0]
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertGreater(float(param.grad.abs().sum()), 0.0, name)
            else:
                self.assertIsNone(param.grad, name)


class AnchorTests(unittest.TestCase):
    def test_matches_official_soft_target_cross_entropy(self):
        generator = torch.Generator().manual_seed(0)
        masks, teacher = (torch.randn(2, 4, 8, 8, generator=generator) * 3 for _ in range(2))
        anchor, kl = trip_anchor(masks, teacher)
        # nets/coop2_NR_data.py：-tea_prob * log_softmax(logits / T) * T * T，对类别求和、对样本取平均；
        # 每个像素、每个掩码是一个二分类，两类的 logits 为 (m, 0)
        T = 1.0
        logits = torch.stack((masks, torch.zeros_like(masks)), dim=-1).reshape(-1, 2)
        tea_logits = torch.stack((teacher, torch.zeros_like(teacher)), dim=-1).reshape(-1, 2)
        tea_prob = F.softmax(tea_logits / T, dim=-1)
        official = (-tea_prob * F.log_softmax(logits / T, -1) * T * T).sum(1).mean()
        torch.testing.assert_close(anchor, official)
        expected_kl = (tea_prob * (tea_prob.log() - F.log_softmax(logits, -1))).sum(1).mean()
        torch.testing.assert_close(kl, expected_kl, rtol=1e-4, atol=1e-6)
        self.assertAlmostEqual(float(trip_anchor(teacher, teacher)[1]), 0.0, places=6)


def make_method(**overrides):
    args = dict(device='cpu', lr=5e-4, weight_decay=0.01, prompt_tokens=4, decoder_prompt_tokens=4, trip_experts=2,
                trip_alpha=1.0, trip_gamma=0.8, trip_capacity_train=1.0, trip_capacity_infer=2.0, seed=0,
                iters=2, num_classes=2, sam_checkpoint=None)
    args.update(overrides)
    torch.manual_seed(0)
    with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
        return TRIPSAM(SimpleNamespace(**args), {0: 3, 2: 1})


class TRIPMethodTests(unittest.TestCase):
    def test_recipe_schedule_aggregation_and_components(self):
        method = make_method(lr=0.05)
        optimizer = method.make_optimizer()
        self.assertIs(type(optimizer), torch.optim.AdamW)
        self.assertEqual((optimizer.defaults['betas'], optimizer.defaults['eps'], optimizer.defaults['weight_decay']),
                         ((0.9, 0.98), 1e-7, 0.01))
        method.before_step(optimizer, 0, 0, 1)
        self.assertEqual(optimizer.param_groups[0]['lr'], 0.05)
        method.before_step(optimizer, 3, 5, 9)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'], 0.05 * 0.8 ** 3)
        self.assertFalse(method.has_private_params)
        self.assertEqual(set(method.global_state), {n for n, p in method.model.named_parameters() if p.requires_grad})

        updates = {}
        original = TRIPSAM.collect_update

        def record(self, client_id, update):
            updates[client_id] = copy.deepcopy(update)
            original(self, client_id, update)

        loaders = {}
        for c, seed in ((0, 3), (2, 4)):
            images, labels = tiny_images(2, seed)
            loaders[c] = DataLoader(TensorDataset(images, labels), batch_size=2)
        with patch.object(TRIPSAM, 'collect_update', record):
            losses = {c: method.client_train(c, loader, 0) for c, loader in loaders.items()}
        method.server_aggre()
        for name, value in method.global_state.items():
            torch.testing.assert_close(value, 0.75 * updates[0][name] + 0.25 * updates[2][name])
        self.assertFalse(torch.equal(updates[0]['mask_decoder.experts'], updates[2]['mask_decoder.experts']))
        nbytes = sum(v.numel() * 4 for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {0: (nbytes, nbytes), 2: (nbytes, nbytes)})
        for c, loss in losses.items():
            parts = method.last_components[c]
            self.assertEqual(tuple(parts), LOSS_COMPONENTS)
            self.assertAlmostEqual(loss, parts['segmentation'] + parts['anchor'], places=5)
            self.assertGreaterEqual(parts['anchor_kl'], -1e-6)
            self.assertLess(parts['anchor_kl'], parts['anchor'])
        self.assertIs(method.personal_model(2), method.global_model())

    def test_alpha_zero_skips_the_teacher(self):
        method = make_method(trip_alpha=0.0)
        self.assertFalse(method.model.teacher)
        images, labels = tiny_images(2, 3)
        loss = method.client_train(0, DataLoader(TensorDataset(images, labels), batch_size=2), 0)
        parts = method.last_components[0]
        self.assertEqual((parts['anchor'], parts['anchor_kl']), (0.0, 0.0))
        self.assertAlmostEqual(loss, parts['segmentation'], places=6)
        self.assertEqual(method.model._teachers, {})


class TinyTRIPSegmenter(TinySegmenter):
    """主循环用的替身：两个 1×4 的专家按图像亮度（无参数）混合后加到特征上；教师为不加专家的特征。"""

    def __init__(self):
        super().__init__()
        self.experts = nn.Parameter(torch.randn(2, 4) * 0.02)
        self.teacher = True
        self.last_masks = self.last_teacher = None

    def forward(self, images):
        feats = torch.relu(self.encoder(images))
        brightness = images.mean(dim=(1, 2, 3))
        weights = torch.stack((brightness, 1 - brightness), dim=1)
        self.last_masks = feats + (weights @ self.experts).view(-1, 4, 1, 1)
        self.last_teacher = feats.detach() if self.training else None
        return self.head(self.last_masks)


def run_trip(save_path, *extra):
    with patch.object(TRIPSAM, 'build_model', lambda self, args: TinyTRIPSegmenter()):
        return run(save_path, '--alg', 'trip_sam', '--lr', '0.05', *extra)


class TRIPMainLoopTests(unittest.TestCase):
    def test_best_checkpoint_and_early_stop_are_separate(self):
        check_best_checkpoint_and_early_stop(self, run_trip)

    def test_components_and_resume(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            prefix, full = run_trip(os.path.join(tmp, 'full'), *common)
            self.assertTrue(all(e['P_val'] == e['G_val'] for e in read_jsonl(prefix + '_evals.jsonl')))
            for record in read_jsonl(prefix + '_rounds.jsonl'):
                for c, parts in record['components'].items():
                    self.assertAlmostEqual(record['loss'][c], parts['segmentation'] + parts['anchor'], places=5)
            original = TRIPSAM.client_train

            def crash_in_round_5(self, client_id, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(TRIPSAM, 'client_train', crash_in_round_5):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_trip(os.path.join(tmp, 'crash'), *common)
            _, resumed = run_trip(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_fingerprints(self):
        args = _legacy_args(['--alg', 'trip_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.prompt_tokens, args.decoder_prompt_tokens,
                          args.trip_experts, args.trip_alpha, args.trip_gamma, args.trip_capacity_train,
                          args.trip_capacity_infer), (5e-4, 0.01, 8, 8, 4, 1.0, 0.8, 1.0, 2.0))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/trip_sam')
        for flags in (['--trip_experts', '2'], ['--trip_alpha', '0.8'], ['--trip_gamma', '1'],
                      ['--trip_capacity_train', '1.2'], ['--trip_capacity_infer', '1'], ['--prompt_tokens', '16']):
            other = _legacy_args(['--alg', 'trip_sam', *flags])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))
        # 其他方法忽略 TRIP 参数，指纹不变
        for alg in ('fedvpt_sam', 'fedpgp_sam', 'fedavglora_sam'):
            base = _legacy_args(['--alg', alg])
            with_trip = _legacy_args(['--alg', alg, '--trip_experts', '2', '--trip_gamma', '1'])
            self.assertEqual(main_sam.experiment_fingerprint(base, 1), main_sam.experiment_fingerprint(with_trip, 1))



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
