"""SAM FedAvg + PEGO-SAM† 的 CPU 回归测试：LoRA 组的位置与前向、与官方正则循环的数值和梯度对照、
Adam 配方、逐层逐组的 A/B 分别聚合、损失分量记录、主循环的选模早停与续训；不需要 GPU 或 SAM 权重。"""

import copy
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.fedpego_sam import LOSS_COMPONENTS, FedPEGOSAM
from network.SAM import sam_seg
from network.SAM.sam_lora import decoder_attentions
from network.SAM.sam_pego import PEGOProjection, PEGOQVLinear, inject_sam_pego, sam_pego_penalties
from tests.test_sam_components import TinySegmenter
from tests.test_sam_lora import tiny_segmenter
from tests.test_sam_main import check_best_checkpoint_and_early_stop, read_jsonl, run
from util.sam.metrics import segmentation_loss


def official_penalties(model):
    """官方 PEGO.update（domainbed/algorithms/algorithms.py）的正则循环，逐组显式算出 B_i A_i。
    官方只有融合 qkv 的 q、v；解码器独立的 q_proj、v_proj 按同一公式计算。"""
    preserve, diversify = 0, 0
    for module in model.modules():
        if isinstance(module, PEGOQVLinear):
            w, n = module.linear.weight, module.linear.in_features
            pairs = [(w[:n, :], module.adapter_q), (w[-n:, :], module.adapter_v)]
        elif isinstance(module, PEGOProjection):
            pairs = [(module.linear.weight, module.adapter)]
        else:
            continue
        for weight, group in pairs:
            ab = [torch.mm(b, a) for a, b in zip(group.lora_A, group.lora_B)]
            for i in range(len(ab)):
                preserve = preserve + torch.abs(torch.mm(weight, ab[i].T)).sum()
                for j in range(i + 1, len(ab)):
                    diversify = diversify + torch.abs(torch.mm(ab[i], ab[j].T)).sum()
    return preserve, diversify


def randomize_b(model, std=0.1):
    """B 初始化为 0 时正则和它的梯度都是 0；测试时随机化 B，让各项都非零。"""
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if '.lora_B.' in name:
                param.copy_(torch.randn(param.shape, generator=generator) * std)


class PEGOModuleTests(unittest.TestCase):
    def test_qv_linear_matches_official_qkv_update(self):
        torch.manual_seed(0)
        base = nn.Linear(12, 36)
        layer = PEGOQVLinear(copy.deepcopy(base), r=2, groups=3)
        randomize_b(layer)
        x = torch.randn(2, 3, 5, 12)
        # 官方 _LoRA_qkv_timm.forward：qkv[..., :dim] 与 qkv[..., -dim:] 逐组加 B_i(A_i x)，组间直接相加
        expected = base(x)
        for i in range(3):
            expected[..., :12] += x @ layer.adapter_q.lora_A[i].T @ layer.adapter_q.lora_B[i].T
            expected[..., -12:] += x @ layer.adapter_v.lora_A[i].T @ layer.adapter_v.lora_B[i].T
        torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(layer(x)[..., 12:24], base(x)[..., 12:24])
        self.assertEqual({n for n, p in layer.named_parameters() if p.requires_grad},
                         {f'adapter_{p}.lora_{f}.{i}' for p in 'qv' for f in 'AB' for i in range(3)})

        # 解码器的单个矩形投影：同样逐组相加，拼接成一次乘法后结果不变
        projection = PEGOProjection(nn.Linear(12, 5), r=2, groups=3)
        randomize_b(projection)
        expected = projection.linear(x) + sum(x @ a.T @ b.T for a, b in zip(projection.adapter.lora_A,
                                                                             projection.adapter.lora_B))
        torch.testing.assert_close(projection(x), expected, rtol=1e-5, atol=1e-5)

    def test_single_lora_has_no_diversify_term(self):
        torch.manual_seed(0)
        model = nn.ModuleDict({'qkv': PEGOQVLinear(nn.Linear(8, 24), r=2, groups=1)})
        randomize_b(model, std=1.0)
        preserve, diversify = sam_pego_penalties(model)
        torch.testing.assert_close(preserve, official_penalties(model)[0], rtol=1e-5, atol=0)
        self.assertEqual(float(diversify.detach()), 0.0)

    def test_injection_places_groups_and_keeps_initial_output(self):
        torch.manual_seed(0)
        model = tiny_segmenter().eval()
        reference = copy.deepcopy(model)
        inject_sam_pego(model, r=2, groups=4)
        for block in model.image_encoder.blocks:
            self.assertIsInstance(block.attn.qkv, PEGOQVLinear)
        attentions = decoder_attentions(model.mask_decoder)
        self.assertEqual(len(attentions), 7)
        for attn in attentions:
            self.assertIsInstance(attn.q_proj, PEGOProjection)
            self.assertIsInstance(attn.v_proj, PEGOProjection)
            self.assertIsInstance(attn.k_proj, nn.Linear)
            self.assertIsInstance(attn.out_proj, nn.Linear)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all('.lora_' in n or n.startswith('head.') for n in trainable), trainable)
        # 每个投影 4 组 A、B，编码器 2 个 block × q、v，解码器 7 处注意力 × q、v
        self.assertEqual(sum('.lora_' in n for n in trainable), (2 * 2 + 7 * 2) * 4 * 2)

        # B=0 时注入的投影与它包住的原线性层逐位相同
        with torch.no_grad():
            qkv, cross = model.image_encoder.blocks[0].attn.qkv, attentions[1].q_proj
            x, tokens = torch.randn(2, 4, 4, 32), torch.randn(1, 7, 256)
            self.assertTrue(torch.equal(qkv(x), qkv.linear(x)))
            self.assertTrue(torch.equal(cross(tokens), cross.linear(tokens)))
        # 整网输出与注入前相同。两个模型实例在 CPU 上偶尔差 1e-5 量级（MKL 的求和顺序），不比逐位
        images = torch.rand(1, 3, 1024, 1024, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            torch.testing.assert_close(model(images), reference(images), rtol=1e-4, atol=1e-4)
        model.train()
        model(images).sum().backward()
        qkv = model.image_encoder.blocks[0].attn.qkv
        self.assertGreater(float(qkv.adapter_q.lora_B[3].grad.abs().sum()), 0.0)
        self.assertIsNone(qkv.linear.weight.grad)

    def test_penalties_match_official_loop_on_tiny_sam(self):
        torch.manual_seed(0)
        model = inject_sam_pego(tiny_segmenter(), r=2, groups=3)
        randomize_b(model)
        preserve, diversify = sam_pego_penalties(model)
        want_preserve, want_diversify = official_penalties(model)
        torch.testing.assert_close(preserve, want_preserve, rtol=1e-5, atol=0)
        torch.testing.assert_close(diversify, want_diversify, rtol=1e-5, atol=0)
        self.assertGreater(float(diversify.detach()), 0.0)
        with self.assertRaisesRegex(ValueError, 'no PEGO projections'):
            sam_pego_penalties(TinySegmenter())

    def test_penalty_gradients_match_official_loop(self):
        # 用小矩阵比梯度：L1 的梯度是符号，矩阵很大时总有极接近 0 的元素，两种结合顺序的舍入会让符号不同
        torch.manual_seed(0)
        model = nn.ModuleDict({'qkv': PEGOQVLinear(nn.Linear(8, 24), r=2, groups=3),
                               'rectangular': PEGOProjection(nn.Linear(8, 4), r=2, groups=3)})
        randomize_b(model, std=1.0)
        factors = [p for n, p in model.named_parameters() if '.lora_' in n]
        got = torch.autograd.grad(1e-3 * sum(sam_pego_penalties(model)), factors)
        want = torch.autograd.grad(1e-3 * sum(official_penalties(model)), factors)
        for g, w in zip(got, want):
            self.assertGreater(float(g.abs().sum()), 0.0)
            torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-8)

    def test_real_vit_b_parameter_count_matches_rank_16_lora(self):
        model = inject_sam_pego(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2), r=4, groups=4)
        encoder = sum(p.numel() for p in model.image_encoder.parameters() if p.requires_grad)
        decoder = sum(p.numel() for p in model.mask_decoder.parameters() if p.requires_grad)
        self.assertEqual((encoder, decoder), (12 * 2 * 4 * 4 * (768 + 768), 94_208))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 684_042)
        self.assertEqual(sum('.lora_' in n for n, p in model.named_parameters() if p.requires_grad),
                         (12 * 2 + 7 * 2) * 4 * 2)


class FedPEGOMethodTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(device='cpu', lr=5e-4, weight_decay=0.0, lora_r=2, pego_groups=3,
                               pego_lambda=1e-3, iters=2, num_classes=2, sam_checkpoint=None)
        torch.manual_seed(0)
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
            self.method = FedPEGOSAM(args, {0: 3, 2: 1})
        generator = torch.Generator().manual_seed(3)
        self.loaders = {}
        for c in (0, 2):
            images = torch.rand(2, 3, 1024, 1024, generator=generator)
            labels = (torch.rand(2, 2, 256, 256, generator=generator) > 0.5).float()
            self.loaders[c] = DataLoader(TensorDataset(images, labels), batch_size=1)

    def test_recipe_groupwise_aggregation_and_loss_components(self):
        method = self.method
        optimizer = method.make_optimizer()
        self.assertIs(type(optimizer), torch.optim.Adam)
        self.assertEqual((optimizer.defaults['lr'], optimizer.defaults['betas'], optimizer.defaults['eps'],
                          optimizer.defaults['weight_decay']), (5e-4, (0.9, 0.999), 1e-8, 0.0))
        trainable = {n for n, p in method.model.named_parameters() if p.requires_grad}
        self.assertEqual(set(method.global_state), trainable)
        frozen = method.model.image_encoder.blocks[0].attn.qkv.linear.weight.detach().clone()

        updates = {}
        original = FedPEGOSAM.collect_update

        def record(self, client_id, update):
            updates[client_id] = copy.deepcopy(update)
            original(self, client_id, update)

        with patch.object(FedPEGOSAM, 'collect_update', record):
            losses = {c: method.client_train(c, loader, 0) for c, loader in self.loaders.items()}
        method.server_aggre()
        # 每层、每个投影、每组的 A 和 B 各自按样本数 3:1 加权平均，组之间不混合
        for name, value in method.global_state.items():
            torch.testing.assert_close(value, 0.75 * updates[0][name] + 0.25 * updates[2][name])
        prefix = 'image_encoder.blocks.0.attn.qkv.adapter_q.lora_'
        self.assertFalse(torch.equal(method.global_state[prefix + 'A.0'], method.global_state[prefix + 'A.1']))
        self.assertGreater(float(method.global_state[prefix + 'B.2'].abs().sum()), 0.0)
        torch.testing.assert_close(method.model.image_encoder.blocks[0].attn.qkv.linear.weight, frozen)
        nbytes = 4 * sum(p.numel() for p in method.model.parameters() if p.requires_grad)
        self.assertEqual(method.communication_payloads(), {0: (nbytes, nbytes), 2: (nbytes, nbytes)})

        # 每步记录的分量：第一步 B=0，正则为 0；之后 B 非零，正则为正。返回的损失是总目标的步均值
        for c, loss in losses.items():
            parts = method.last_components[c]
            self.assertEqual(tuple(parts), LOSS_COMPONENTS)
            self.assertTrue(math.isclose(parts['regularization'], 1e-3 * (parts['preserve'] + parts['diversify']),
                                         rel_tol=1e-5))
            self.assertGreater(parts['regularization'], 0.0)
            self.assertAlmostEqual(loss, parts['segmentation'] + parts['regularization'], places=5)

        method.global_model()
        images, labels = next(iter(self.loaders[0]))
        outputs = method.model(images)
        preserve, diversify = sam_pego_penalties(method.model)
        torch.testing.assert_close(method.training_loss(outputs, labels),
                                   segmentation_loss(outputs, labels) + 1e-3 * (preserve + diversify))


class TinyPEGOSegmenter(TinySegmenter):
    """主循环用的替身：1×1 卷积换成逐像素的冻结线性层加两个秩 1 的 PEGO LoRA。"""

    def __init__(self):
        super().__init__()
        self.encoder = PEGOProjection(nn.Linear(3, 4), r=1, groups=2)

    def forward(self, images):
        features = self.encoder(images.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.head(torch.relu(features))


def run_pego(save_path, *extra):
    with patch.object(FedPEGOSAM, 'build_model', lambda self, args: TinyPEGOSegmenter()):
        return run(save_path, '--alg', 'fedpego_sam', *extra)


class FedPEGOMainLoopTests(unittest.TestCase):
    def test_loss_components_and_resume(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            prefix, full = run_pego(os.path.join(tmp, 'full'), *common)
            self.assertEqual((full['config']['pego_groups'], full['config']['pego_lambda']), (4, 1e-3))
            for record in read_jsonl(prefix + '_rounds.jsonl'):
                self.assertEqual(set(record['components']), set(record['loss']))
                for c, parts in record['components'].items():
                    self.assertAlmostEqual(record['loss'][c], parts['segmentation'] + parts['regularization'],
                                           places=5)
                    # 第 1 轮只有一步的客户端 B 仍为 0，正则为 0；之后各轮正则都为正
                    if record['round'] > 1:
                        self.assertGreater(parts['regularization'], 0.0)

            original = FedPEGOSAM.client_train

            def crash_in_round_5(self, client_id, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(FedPEGOSAM, 'client_train', crash_in_round_5):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_pego(os.path.join(tmp, 'crash'), *common)
            _, resumed = run_pego(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)

    def test_best_checkpoint_and_early_stop_are_separate(self):
        check_best_checkpoint_and_early_stop(self, run_pego)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_fingerprints(self):
        args = _legacy_args(['--alg', 'fedpego_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.lora_r, args.pego_groups, args.pego_lambda),
                         (5e-4, 0.0, 4, 4, 1e-3))
        self.assertIsNone(args.lora_alpha)
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedpego_sam')
        for flags in (['--pego_lambda', '0'], ['--pego_groups', '2'], ['--lora_r', '8']):
            other = _legacy_args(['--alg', 'fedpego_sam', *flags])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))
        # 其他方法忽略 PEGO 参数，指纹不变，正在运行的实验仍能续训
        lora = ['--alg', 'fedavglora_sam', '--lr', '5e-4', '--weight_decay', '0.1', '--lora_r', '16',
                '--lora_alpha', '16', '--lora_dropout', '0', '--warmup_ratio', '0.06', '--max_grad_norm', '1.0']
        self.assertEqual(main_sam.experiment_fingerprint(_legacy_args(lora), 1),
                         main_sam.experiment_fingerprint(_legacy_args(lora + ['--pego_lambda', '0']), 1))



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
