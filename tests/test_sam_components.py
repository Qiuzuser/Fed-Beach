"""SAM benchmark 组件的 CPU 回归测试：数据划分、指标、效率统计和 FedAvg 聚合；不需要 GPU 或 SAM 权重。"""

import copy
import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.SAM.fedavg_sam import FedAvgSAM
from util.sam.efficiency import SAMEfficiencyTracker, format_params
from util.sam.metrics import dice_scores, evaluate, segmentation_loss



class TinySegmenter(nn.Module):
    """代替 SAMSegmenter：冻结的 prompt_encoder 加可训练的 1×1 卷积，输入 8×8 图像，输出两类 logits。"""

    def __init__(self):
        super().__init__()
        self.prompt_encoder = nn.Linear(2, 2)
        for param in self.prompt_encoder.parameters():
            param.requires_grad_(False)
        self.encoder = nn.Conv2d(3, 4, 1)
        self.head = nn.Conv2d(4, 2, 1)
        self.reference_params = sum(p.numel() for name, p in self.named_parameters()
                                    if not name.startswith('head.'))

    def forward(self, images):
        return self.head(torch.relu(self.encoder(images)))


def tiny_dataset(n, seed):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, 8, 8, generator=generator)
    labels = torch.stack([images[:, 0] > 0.5, images[:, 1] > 0.7], dim=1).float()
    return TensorDataset(images, labels)


def tiny_args(**overrides):
    args = dict(device='cpu', lr=1e-2, weight_decay=0.01, num_classes=2, sam_checkpoint=None)
    args.update(overrides)
    return SimpleNamespace(**args)






class MetricTests(unittest.TestCase):
    def test_dice_conventions(self):
        labels = torch.zeros(4, 1, 4, 4)
        labels[1, 0, :2] = 1      # 预测为空、标签非空 -> 0
        labels[2, 0, :2] = 1      # 完全重合 -> 1
        labels[3, 0, :2] = 1      # 预测多出一倍 -> 2*8/(16+8)
        logits = torch.full((4, 1, 4, 4), -5.0)
        logits[2, 0, :2] = 5
        logits[3] = 5
        scores = dice_scores(logits, labels)[:, 0]
        torch.testing.assert_close(scores, torch.tensor([1.0, 0.0, 1.0, 16 / 24]))

    def test_evaluate_averages_images_then_classes(self):
        model = TinySegmenter()
        loader = DataLoader(tiny_dataset(5, seed=0), batch_size=2)
        result = evaluate(model, loader, 'cpu', ['OD', 'OC'])
        self.assertEqual(result['n'], 5)
        self.assertAlmostEqual(result['dice'], (result['od_dice'] + result['oc_dice']) / 2, places=6)

    def test_loss_matches_monai_dice_plus_bce(self):
        try:
            from monai.losses import DiceLoss
        except ImportError:
            self.skipTest('monai not installed')
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(3, 2, 16, 16, generator=generator)
        labels = (torch.rand(3, 2, 16, 16, generator=generator) > 0.6).float()
        labels[0, 1] = 0  # 空标签
        expected = (DiceLoss(sigmoid=True, squared_pred=True, reduction='mean')(logits, labels)
                    + nn.BCEWithLogitsLoss()(logits, labels))
        torch.testing.assert_close(segmentation_loss(logits, labels), expected)


class EfficiencyTests(unittest.TestCase):
    def test_params_format_and_communication(self):
        self.assertEqual(format_params(68_400_000, 7_125_000_000), '68.4M(0.96%)')
        self.assertEqual(format_params(684_042, 93_735_472), '0.7M(0.73%)')
        self.assertEqual(format_params(47_370, 93_735_472), '0.047M(0.05%)')
        model = TinySegmenter()
        tracker = SAMEfficiencyTracker(model, [0, 2], model.reference_params)
        with self.assertRaises(ValueError):
            tracker.complete_round({0: (1, 1)})
        tracker.complete_round({0: (10, 20), 2: (10, 20)})
        tracker.complete_round({0: (10, 20), 2: (10, 20)})
        snap = tracker.snapshot()
        self.assertEqual((snap['upload_bytes'], snap['download_bytes'], snap['comm_bytes']), (40, 80, 120))
        self.assertEqual(snap['trainable_params'], 4 * 3 + 4 + 2 * 4 + 2)
        restored = SAMEfficiencyTracker(model, [0, 2], model.reference_params)
        restored.load_state_dict(copy.deepcopy(tracker.state_dict()))
        self.assertEqual(restored.snapshot(), snap)
        with self.assertRaises(ValueError):
            SAMEfficiencyTracker(model, [0, 1], model.reference_params).load_state_dict(tracker.state_dict())


def train_locally(model, state, loader, lr, weight_decay):
    """不经过 FedAvgSAM，独立实现一个客户端的一轮本地训练（新建 AdamW，1 个 epoch）。"""
    model = copy.deepcopy(model)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=weight_decay)
    for images, labels in loader:
        loss = segmentation_loss(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


class FedAvgSAMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda args: TinySegmenter()):
            self.method = FedAvgSAM(tiny_args(), {0: 6, 2: 2})
        self.loaders = {0: DataLoader(tiny_dataset(6, seed=1), batch_size=2),
                        2: DataLoader(tiny_dataset(2, seed=2), batch_size=2)}

    def run_round(self, round_idx):
        for c, loader in self.loaders.items():
            self.method.client_train(c, loader, round_idx)
        self.method.server_aggre()

    def test_sample_weighted_average_with_fresh_optimizer_every_round(self):
        reference_model = copy.deepcopy(self.method.model)
        frozen = self.method.model.prompt_encoder.weight.detach().clone()
        for round_idx in range(2):
            start = copy.deepcopy(self.method.global_state)
            local = {c: train_locally(reference_model, start, loader, 1e-2, 0.01)
                     for c, loader in self.loaders.items()}
            self.run_round(round_idx)
            for name, value in self.method.global_state.items():
                torch.testing.assert_close(value, 0.75 * local[0][name] + 0.25 * local[2][name])
        self.assertNotIn('prompt_encoder.weight', self.method.global_state)
        torch.testing.assert_close(self.method.model.prompt_encoder.weight, frozen)

    def test_payloads_and_personal_model(self):
        self.run_round(0)
        trainable = sum(p.numel() for p in self.method.model.parameters() if p.requires_grad)
        self.assertEqual(self.method.communication_payloads(),
                         {0: (4 * trainable, 4 * trainable), 2: (4 * trainable, 4 * trainable)})
        self.assertFalse(FedAvgSAM.has_private_params)
        self.assertIs(self.method.personal_model(0), self.method.global_model())
        params = dict(self.method.model.named_parameters())
        for name, value in self.method.global_state.items():
            torch.testing.assert_close(params[name].detach(), value)

    def test_state_dict_round_trip(self):
        self.run_round(0)
        state = copy.deepcopy(self.method.state_dict())
        self.run_round(1)
        self.method.load_state_dict(state)
        params = dict(self.method.model.named_parameters())
        for name, value in state['global_state'].items():
            torch.testing.assert_close(params[name].detach(), value)


def tiny_sam(checkpoint=None):
    """输入仍是 1024×1024、解码器与原版相同，只把图像编码器缩小，便于在 CPU 上测前向。"""
    from network.SAM.segment_anything.build_sam import _build_sam
    return _build_sam(encoder_embed_dim=32, encoder_depth=2, encoder_num_heads=2,
                      encoder_global_attn_indexes=[1], checkpoint=checkpoint)


class SAMSegmenterTests(unittest.TestCase):
    def test_parameter_split_matches_medsam_full_fine_tuning(self):
        from network.SAM.sam_seg import SAMSegmenter
        model = SAMSegmenter(checkpoint=None, num_classes=2)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(model.reference_params, 93_735_472)
        # 93,729,262 减去冻结的 IoU 预测头 132,612
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 93_596_650)
        self.assertFalse(any(name.startswith('prompt_encoder.') for name in trainable))
        self.assertFalse(any(name.startswith('mask_decoder.iou_prediction_head.') for name in trainable))
        self.assertIn('mask_decoder.iou_token.weight', trainable)
        self.assertTrue(any(name.startswith('image_encoder.') for name in trainable))
        self.assertTrue(any(name.startswith('mask_decoder.transformer.') for name in trainable))
        self.assertIn('head.weight', trainable)

    def test_zero_prompt_forward_is_per_image_for_any_batch(self):
        from network.SAM import sam_seg
        torch.manual_seed(0)
        with patch.dict(sam_seg.sam_model_registry, {'vit_b': tiny_sam}):
            model = sam_seg.SAMSegmenter(checkpoint=None, num_classes=2).eval()
        prompt_calls, decoder_inputs = [], []
        prompt_forward, predict_masks = model.prompt_encoder.forward, model.mask_decoder.predict_masks

        def record_prompt(*args, **kwargs):
            prompt_calls.append((args, kwargs))
            return prompt_forward(*args, **kwargs)

        def record_decoder(**kwargs):
            decoder_inputs.append(kwargs)
            return predict_masks(**kwargs)

        images = torch.rand(3, 3, 1024, 1024, generator=torch.Generator().manual_seed(1))
        with patch.object(model.prompt_encoder, 'forward', record_prompt), \
                patch.object(model.mask_decoder, 'predict_masks', record_decoder), torch.no_grad():
            batched = model(images)
            single = torch.cat([model(images[i:i + 1]) for i in range(3)])

        self.assertEqual(tuple(batched.shape), (3, 2, 256, 256))
        torch.testing.assert_close(batched, single, rtol=1e-4, atol=1e-4)
        # 没有点、框、掩码，也就没有假点和 not_a_point 占位 token
        for args, kwargs in prompt_calls:
            self.assertEqual(args, ())
            self.assertEqual(kwargs, {'points': None, 'boxes': None, 'masks': None})
        sparse = decoder_inputs[0]['sparse_prompt_embeddings']
        dense = decoder_inputs[0]['dense_prompt_embeddings']
        self.assertEqual(tuple(sparse.shape), (3, 0, 256))
        self.assertEqual(tuple(dense.shape), (3, 256, 64, 64))
        no_mask = model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        torch.testing.assert_close(dense, no_mask.expand(3, -1, 64, 64))
        self.assertNotEqual(float(no_mask.abs().sum()), 0.0)


if __name__ == '__main__':
    unittest.main()
