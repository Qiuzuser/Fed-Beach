"""SAM FedVPT-SAM† 的 CPU 回归测试：编码器 prompt 与 VPT 官方窗口注意力做法的数值对照、窗口共享、
解码器 prompt 的位置、可训练范围与参数量、prompt dropout、SGD 配方与 warmup+余弦日程、逐张量聚合、
主循环的选模早停与续训；不需要 GPU 或 SAM 权重。"""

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
from alg.SAM.fedvpt_sam import FedVPTSAM, warmup_cosine
from network.SAM import sam_seg
from network.SAM.sam_vpt import PromptedBlock, PromptedMaskDecoder, inject_sam_vpt, prompted_attention, xavier_bound
from network.SAM.segment_anything.modeling.image_encoder import (
    Attention, Block, add_decomposed_rel_pos, window_partition, window_unpartition)
from tests.test_sam_components import TinySegmenter
from tests.test_sam_lora import tiny_segmenter
from tests.test_sam_main import check_best_checkpoint_and_early_stop, read_jsonl, run


def official_prompt_attention(attn, x, prompt):
    """按 VPT 官方 PromptedWindowAttention 的写法：prompt 拼在每个窗口的 token 序列前面一起做注意力，
    相对位置偏置在 prompt 所在的行、列补 0，最后丢掉 prompt 位置的输出。"""
    B, H, W, C = x.shape
    n = prompt.shape[0]
    tokens = torch.cat((prompt.unsqueeze(0).expand(B, -1, -1), x.reshape(B, H * W, C)), dim=1)
    qkv = attn.qkv(tokens).reshape(B, n + H * W, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, B * attn.num_heads, n + H * W, -1).unbind(0)
    scores = (q * attn.scale) @ k.transpose(-2, -1)
    if attn.use_rel_pos:
        spatial_bias = add_decomposed_rel_pos(torch.zeros(B * attn.num_heads, H * W, H * W), q[:, n:],
                                              attn.rel_pos_h, attn.rel_pos_w, (H, W), (H, W))
        bias = torch.zeros_like(scores)
        bias[:, n:, n:] = spatial_bias
        scores = scores + bias
    out = scores.softmax(dim=-1) @ v
    out = out[:, n:].reshape(B, attn.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return attn.proj(out)


def official_block(block, prompt, x):
    """VPT 官方 PromptedSwinTransformerBlock 的顺序：prompt 与图像 token 一起过 norm1，同一组 prompt
    复制到每个窗口参与注意力，图像 token 做残差和 MLP；prompt 的输出在 deep 模式下被下一层替换。"""
    shortcut = x
    tokens = block.norm1(torch.cat((prompt.unsqueeze(0).expand(x.shape[0], -1, -1),
                                    x.reshape(x.shape[0], -1, x.shape[-1])), dim=1))
    n = prompt.shape[0]
    p_norm, x_norm = tokens[0, :n], tokens[:, n:].reshape(x.shape)
    if block.window_size > 0:
        H, W = x.shape[1], x.shape[2]
        windows, pad_hw = window_partition(x_norm, block.window_size)
        out = window_unpartition(official_prompt_attention(block.attn, windows, p_norm),
                                 block.window_size, pad_hw, (H, W))
    else:
        out = official_prompt_attention(block.attn, x_norm, p_norm)
    out = shortcut + out
    return out + block.mlp(block.norm2(out))


def randomize_rel_pos(attn, generator):
    with torch.no_grad():
        attn.rel_pos_h.copy_(torch.randn(attn.rel_pos_h.shape, generator=generator) * 0.5)
        attn.rel_pos_w.copy_(torch.randn(attn.rel_pos_w.shape, generator=generator) * 0.5)


class PromptAttentionTests(unittest.TestCase):
    def test_matches_official_prompt_attention_for_windows_and_global(self):
        generator = torch.Generator().manual_seed(0)
        torch.manual_seed(0)
        for size in (7, 9):
            attn = Attention(32, num_heads=2, use_rel_pos=True, input_size=(size, size))
            randomize_rel_pos(attn, generator)
            x = torch.randn(3, size, size, 32, generator=generator)
            prompt = torch.randn(4, 32, generator=generator)
            torch.testing.assert_close(prompted_attention(attn, x, prompt),
                                       official_prompt_attention(attn, x, prompt), rtol=1e-5, atol=1e-5)

    def test_block_matches_official_order_with_shared_window_prompts(self):
        generator = torch.Generator().manual_seed(1)
        torch.manual_seed(1)
        for window_size in (5, 0):   # 5：16×16 的输入补零到 20×20、切成 16 个窗口；0：全局注意力
            block = Block(32, num_heads=2, use_rel_pos=True, window_size=window_size, input_size=(16, 16))
            randomize_rel_pos(block.attn, generator)
            prompted = PromptedBlock(copy.deepcopy(block), num_tokens=3)
            x = torch.randn(2, 16, 16, 32, generator=generator)
            torch.testing.assert_close(prompted(x), official_block(block, prompted.prompt.detach(), x),
                                       rtol=1e-5, atol=1e-5)

    def test_initialization_dropout_and_trainable_scope(self):
        torch.manual_seed(0)
        block = PromptedBlock(Block(32, num_heads=2, window_size=5, input_size=(16, 16)), num_tokens=6,
                              dropout=0.5)
        self.assertEqual(xavier_bound(768), math.sqrt(6 / (3 * 16 * 16 + 768)))
        self.assertLessEqual(float(block.prompt.detach().abs().max()), xavier_bound(32))
        self.assertEqual([n for n, p in block.named_parameters() if p.requires_grad], ['prompt'])
        x = torch.randn(1, 16, 16, 32)
        self.assertFalse(torch.equal(block(x), block(x)))   # 训练时 prompt dropout 每次不同
        block.eval()
        self.assertTrue(torch.equal(block(x), block(x)))


class InjectionTests(unittest.TestCase):
    def test_tiny_sam_prompts_trainable_scope_and_decoder_tokens(self):
        torch.manual_seed(0)
        model = inject_sam_vpt(tiny_segmenter(), num_tokens=3, decoder_tokens=2, dropout=0.0)
        depth = len(model.image_encoder.blocks)
        self.assertTrue(all(isinstance(b, PromptedBlock) for b in model.image_encoder.blocks))
        self.assertIsInstance(model.mask_decoder, PromptedMaskDecoder)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {f'image_encoder.blocks.{i}.prompt' for i in range(depth)}
                         | {'mask_decoder.prompt', 'head.weight', 'head.bias'})
        self.assertEqual(model.mask_decoder.prompt.shape, (2, 256))

        captured = {}
        original = model.mask_decoder.decoder.predict_masks

        def capture(**kwargs):
            captured.update(kwargs)
            return original(**kwargs)

        images = torch.rand(2, 3, 1024, 1024, generator=torch.Generator().manual_seed(1))
        with patch.object(model.mask_decoder.decoder, 'predict_masks', side_effect=capture):
            out = model(images)
        # 零提示时稀疏提示为空，解码器收到的就是这组 prompt；稠密提示仍是 no_mask_embed
        sparse = captured['sparse_prompt_embeddings']
        self.assertEqual(sparse.shape, (2, 2, 256))
        torch.testing.assert_close(sparse[1], model.mask_decoder.prompt.detach())
        no_mask = model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        torch.testing.assert_close(captured['dense_prompt_embeddings'],
                                   no_mask.expand(2, -1, 64, 64))

        out.sum().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertGreater(float(param.grad.abs().sum()), 0.0, name)
            else:
                self.assertIsNone(param.grad, name)

    def test_real_vit_b_parameter_count(self):
        # Prompt 范式统一为编码器每层 8 个、解码器 8 个
        model = inject_sam_vpt(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2), 8, 8, 0.1)
        trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(sum(v for n, v in trainable.items() if n.startswith('image_encoder.')), 73_728)
        self.assertEqual(trainable['mask_decoder.prompt'], 2_048)
        self.assertEqual(sum(trainable.values()), 75_786)


class FedVPTMethodTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(device='cpu', lr=0.01, weight_decay=1e-4, prompt_tokens=3, decoder_prompt_tokens=2,
                               prompt_dropout=0.1, warmup_rounds=10, iters=200, num_classes=2,
                               sam_checkpoint=None)
        torch.manual_seed(0)
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
            self.method = FedVPTSAM(args, {0: 3, 2: 1})
        generator = torch.Generator().manual_seed(3)
        self.loaders = {}
        for c in (0, 2):
            images = torch.rand(2, 3, 1024, 1024, generator=generator)
            labels = (torch.rand(2, 2, 256, 256, generator=generator) > 0.5).float()
            self.loaders[c] = DataLoader(TensorDataset(images, labels), batch_size=1)

    def test_schedule_matches_vpt_warmup_cosine(self):
        self.assertEqual(warmup_cosine(0, 10, 200), 0.0)
        self.assertAlmostEqual(warmup_cosine(5, 10, 200), 0.5)
        self.assertAlmostEqual(warmup_cosine(10, 10, 200), 1.0)
        self.assertAlmostEqual(warmup_cosine(105, 10, 200), 0.5)
        self.assertAlmostEqual(warmup_cosine(200, 10, 200), 0.0)

    def test_sgd_recipe_and_samplewise_aggregation(self):
        method = self.method
        optimizer = method.make_optimizer()
        self.assertIs(type(optimizer), torch.optim.SGD)
        names = {id(p): n for n, p in method.model.named_parameters()}
        self.assertEqual([names[id(p)] for p in optimizer.param_groups[1]['params']], ['head.bias'])
        self.assertEqual((optimizer.param_groups[0]['weight_decay'], optimizer.param_groups[1]['weight_decay']),
                         (1e-4, 0.0))
        self.assertEqual((optimizer.defaults['momentum'], optimizer.defaults['nesterov']), (0.9, False))

        lrs = []
        original_before = FedVPTSAM.before_step

        def record_lr(self, optimizer, round_idx, step, steps_per_round):
            original_before(self, optimizer, round_idx, step, steps_per_round)
            lrs.append((round_idx, optimizer.param_groups[0]['lr']))

        frozen = method.model.image_encoder.blocks[0].block.attn.qkv.weight.detach().clone()
        start = copy.deepcopy(method.global_state)
        with patch.object(FedVPTSAM, 'before_step', record_lr):
            method.client_train(0, self.loaders[0], 0)   # 第 1 轮学习率为 0，参数不变
        for name, value in method._aggregate.items():
            torch.testing.assert_close(value, 0.75 * start[name])
        method._aggregate = None

        updates = {}
        original_collect = FedVPTSAM.collect_update

        def record(self, client_id, update):
            updates[client_id] = copy.deepcopy(update)
            original_collect(self, client_id, update)

        with patch.object(FedVPTSAM, 'collect_update', record), patch.object(FedVPTSAM, 'before_step', record_lr):
            for c, loader in self.loaders.items():
                method.client_train(c, loader, 5)
        method.server_aggre()
        self.assertEqual({round(lr, 12) for r, lr in lrs if r == 0}, {0.0})
        self.assertEqual({round(lr, 12) for r, lr in lrs if r == 5}, {0.005})
        for name, value in method.global_state.items():
            torch.testing.assert_close(value, 0.75 * updates[0][name] + 0.25 * updates[2][name])
        self.assertFalse(torch.equal(method.global_state['mask_decoder.prompt'], start['mask_decoder.prompt']))
        torch.testing.assert_close(method.model.image_encoder.blocks[0].block.attn.qkv.weight, frozen)
        nbytes = 4 * sum(p.numel() for p in method.model.parameters() if p.requires_grad)
        self.assertEqual(method.communication_payloads(), {0: (nbytes, nbytes), 2: (nbytes, nbytes)})
        self.assertIs(method.personal_model(0), method.global_model())


def run_vpt(save_path, *extra):
    with patch.object(FedVPTSAM, 'build_model', lambda self, args: TinySegmenter()):
        return run(save_path, '--alg', 'fedvpt_sam', '--warmup_rounds', '2', *extra)


class FedVPTMainLoopTests(unittest.TestCase):
    def test_best_checkpoint_and_early_stop_are_separate(self):
        check_best_checkpoint_and_early_stop(self, run_vpt)

    def test_resume_after_crash_matches_uninterrupted_run(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            prefix, full = run_vpt(os.path.join(tmp, 'full'), *common)
            self.assertEqual(len(read_jsonl(prefix + '_rounds.jsonl')), 6)
            original = FedVPTSAM.client_train

            def crash_in_round_5(self, client_id, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(FedVPTSAM, 'client_train', crash_in_round_5):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_vpt(os.path.join(tmp, 'crash'), *common)
            _, resumed = run_vpt(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_fingerprints(self):
        args = _legacy_args(['--alg', 'fedvpt_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.prompt_tokens, args.decoder_prompt_tokens,
                          args.prompt_dropout, args.warmup_rounds), (0.01, 1e-4, 8, 8, 0.1, 10))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedvpt_sam')
        for flags in (['--prompt_tokens', '5'], ['--decoder_prompt_tokens', '5'], ['--prompt_dropout', '0'],
                      ['--warmup_rounds', '5']):
            other = _legacy_args(['--alg', 'fedvpt_sam', *flags])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))
        # 同一数据/标签协议下，其他方法忽略无关 Prompt 参数。
        lora = ['--alg', 'fedavglora_sam', '--lr', '5e-4', '--weight_decay', '0.1', '--lora_r', '16',
                '--lora_alpha', '16', '--lora_dropout', '0', '--warmup_ratio', '0.06', '--max_grad_norm', '1.0',
                '--iters', '200', '--batch', '4', '--eval_every', '5', '--patience', '8',
                '--min_train_rounds', '50', '--min_delta', '0.001', '--checkpoint_every', '10', '--seed', '0']
        self.assertEqual(main_sam.experiment_fingerprint(_legacy_args(lora + ['--prompt_tokens', '8']), 1),
                         main_sam.experiment_fingerprint(_legacy_args(lora), 1))



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
