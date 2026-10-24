"""SAM FedAvg+LoRA 的 CPU 回归测试：LoRA 位置、初始化与数值、只训练 LoRA 和输出头、学习率日程、
优化器分组与梯度裁剪、续训指纹；用缩小的图像编码器，不需要 GPU 或 SAM 权重。"""

import copy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.fedavglora_sam import FedAvgLoRASAM, linear_warmup_decay
from network.SAM import sam_seg
from network.common.lora import LoRALinear
from network.SAM.sam_lora import LoRAQVLinear, decoder_attentions, inject_sam_lora
from tests.test_sam_components import tiny_sam


def tiny_segmenter():
    with patch.dict(sam_seg.sam_model_registry, {'vit_b': tiny_sam}):
        return sam_seg.SAMSegmenter(checkpoint=None, num_classes=2)


class LoRAModuleTests(unittest.TestCase):
    def test_qv_linear_equals_merged_linear_with_q_and_v_enabled(self):
        torch.manual_seed(0)
        base = nn.Linear(12, 36)
        layer = LoRAQVLinear(copy.deepcopy(base), r=4, alpha=8.0)
        with torch.no_grad():
            layer.lora_B_q.normal_()
            layer.lora_B_v.normal_()
        x = torch.randn(2, 3, 5, 12)
        # loralib MergedLinear(enable_lora=[True, False, True]) 的增量：k 对应的 12 行为 0
        delta = torch.cat([layer.lora_B_q @ layer.lora_A_q, torch.zeros(12, 12),
                           layer.lora_B_v @ layer.lora_A_v]) * (8.0 / 4)
        torch.testing.assert_close(layer(x), x @ (base.weight + delta).t() + base.bias, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(layer(x)[..., 12:24], base(x)[..., 12:24])
        self.assertEqual({n for n, p in layer.named_parameters() if p.requires_grad},
                         {'lora_A_q', 'lora_B_q', 'lora_A_v', 'lora_B_v'})

    def test_injection_places_lora_on_q_v_and_keeps_initial_output(self):
        torch.manual_seed(0)
        model = tiny_segmenter().eval()
        reference = copy.deepcopy(model)
        inject_sam_lora(model, r=4, alpha=4.0)
        for block in model.image_encoder.blocks:
            self.assertIsInstance(block.attn.qkv, LoRAQVLinear)
        attentions = decoder_attentions(model.mask_decoder)
        self.assertEqual(len(attentions), 7)
        for attn in attentions:
            self.assertIsInstance(attn.q_proj, LoRALinear)
            self.assertIsInstance(attn.v_proj, LoRALinear)
            self.assertIsInstance(attn.k_proj, nn.Linear)
            self.assertIsInstance(attn.out_proj, nn.Linear)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all('.lora_' in n or n.startswith('head.') for n in trainable), trainable)
        self.assertIn('head.weight', trainable)

        images = torch.rand(1, 3, 1024, 1024, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            torch.testing.assert_close(model(images), reference(images), rtol=0, atol=0)

        # B=0 时 A 的梯度为 0、B 有梯度；冻结的原始权重没有梯度
        model.train()
        model(images).sum().backward()
        qkv = model.image_encoder.blocks[0].attn.qkv
        self.assertEqual(float(qkv.lora_A_q.grad.abs().sum()), 0.0)
        self.assertGreater(float(qkv.lora_B_q.grad.abs().sum()), 0.0)
        self.assertIsNone(qkv.linear.weight.grad)

    def test_real_vit_b_parameter_count_with_rank_16(self):
        model = inject_sam_lora(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2), r=16, alpha=16.0)
        lora = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and '.lora_' in n)
        encoder = sum(p.numel() for n, p in model.image_encoder.named_parameters() if p.requires_grad)
        self.assertEqual(encoder, 12 * 2 * (16 * 768 + 768 * 16))
        self.assertEqual(lora - encoder, 94_208)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 684_042)


class ScheduleTests(unittest.TestCase):
    def test_linear_warmup_decay_matches_hf(self):
        self.assertEqual(linear_warmup_decay(0, 4200, 0.06), 0.0)
        self.assertAlmostEqual(linear_warmup_decay(126, 4200, 0.06), 0.5)
        self.assertAlmostEqual(linear_warmup_decay(252, 4200, 0.06), 1.0)
        self.assertAlmostEqual(linear_warmup_decay(2226, 4200, 0.06), 0.5)
        self.assertEqual(linear_warmup_decay(4200, 4200, 0.06), 0.0)
        # 每个客户端的 warmup 都是 200 轮的前 12 轮
        for steps_per_round in (21, 130, 204, 240):
            self.assertEqual(math.ceil(200 * steps_per_round * 0.06), 12 * steps_per_round)


class FedAvgLoRATests(unittest.TestCase):
    def make_method(self, **overrides):
        args = dict(device='cpu', lr=1e-3, weight_decay=0.1, lora_r=4, lora_alpha=4.0, lora_dropout=0.0,
                    warmup_ratio=0.06, max_grad_norm=1.0, iters=2, num_classes=2, sam_checkpoint=None)
        args.update(overrides)
        torch.manual_seed(0)
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
            return FedAvgLoRASAM(SimpleNamespace(**args), {0: 2})

    def loader(self):
        generator = torch.Generator().manual_seed(2)
        images = torch.rand(2, 3, 1024, 1024, generator=generator)
        labels = (torch.rand(2, 2, 256, 256, generator=generator) > 0.5).float()
        return DataLoader(TensorDataset(images, labels), batch_size=1)

    def test_local_training_schedule_groups_clipping_and_payload(self):
        method = self.make_method(max_grad_norm=1e-3)
        groups = method.make_optimizer().param_groups
        names = {id(p): n for n, p in method.model.named_parameters()}
        self.assertEqual([names[id(p)] for p in groups[1]['params']], ['head.bias'])
        self.assertIn('head.weight', [names[id(p)] for p in groups[0]['params']])
        self.assertEqual((groups[0]['weight_decay'], groups[1]['weight_decay']), (0.1, 0.0))

        frozen = method.model.image_encoder.blocks[0].attn.qkv.linear.weight.detach().clone()
        recorded = []
        original = FedAvgLoRASAM.before_step

        def record(self, optimizer, round_idx, step, steps_per_round):
            original(self, optimizer, round_idx, step, steps_per_round)
            norm = torch.norm(torch.stack([p.grad.norm() for p in self.model.parameters() if p.grad is not None]))
            recorded.append((optimizer.param_groups[0]['lr'], float(norm)))

        loader = self.loader()
        with patch.object(FedAvgLoRASAM, 'before_step', record):
            for round_idx in range(2):
                method.client_train(0, loader, round_idx)
                method.server_aggre()
        # 总步数 2 轮 × 2 步 = 4，warmup = ceil(4×0.06) = 1：倍率依次为 0、1、2/3、1/3
        lrs = [lr for lr, _ in recorded]
        for got, want in zip(lrs, [0.0, 1e-3, 2e-3 / 3, 1e-3 / 3]):
            self.assertAlmostEqual(got, want)
        self.assertTrue(all(norm <= 1e-3 * (1 + 1e-4) for _, norm in recorded))
        torch.testing.assert_close(method.model.image_encoder.blocks[0].attn.qkv.linear.weight, frozen)

        trainable = sum(p.numel() for p in method.model.parameters() if p.requires_grad)
        self.assertEqual(set(method.global_state),
                         {n for n, p in method.model.named_parameters() if p.requires_grad})
        self.assertEqual(method.communication_payloads(), {0: (4 * trainable, 4 * trainable)})


class ConfigTests(unittest.TestCase):
    def test_defaults_and_fingerprints(self):
        args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'fedavglora_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.lora_r, args.lora_alpha, args.lora_dropout,
                          args.warmup_ratio, args.max_grad_norm), (5e-4, 0.1, 16, 16.0, 0.0, 0.06, 1.0))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedavglora_sam')
        other = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'fedavglora_sam', '--lora_r', '8'])
        self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))

        # 同一数据/标签协议下，全参数 FedAvg 忽略无关 LoRA 参数。
        fedavg = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'fedavg_sam', '--lr', '1e-4', '--weight_decay', '0.01'])
        with_lora_flags = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--alg', 'fedavg_sam', '--lr', '1e-4', '--weight_decay', '0.01',
                                               '--lora_r', '8'])
        self.assertIsNone(fedavg.lora_r)
        self.assertEqual(main_sam.experiment_fingerprint(fedavg, 1), main_sam.experiment_fingerprint(with_lora_flags, 1))
        self.assertEqual(main_sam.split_metadata(fedavg)['labels']['protocol'], 'nuclei_binary_semantic_v1')



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
