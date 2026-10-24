"""SAM FedPGP-SAM† 的 CPU 回归测试：sigma + UV 的三种前向模式与 prompt 位置、mask token 表征、
与官方公式对照的对比项、两次反传与一次联合反传的梯度相等、共享 / 私有划分与聚合、G 与 P 的模型、
主循环的选模早停与续训；不需要 GPU 或 SAM 权重。"""

import copy
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.fedpgp_sam import LOSS_COMPONENTS, FedPGPSAM, is_private, pgp_contrastive
from network.SAM import sam_seg
from network.SAM.sam_pgp import PGPBlock, PGPMaskDecoder, PGPPrompt, inject_sam_pgp, pop_mask_tokens, set_prompt_mode
from network.SAM.sam_vpt import prompted_block_forward
from tests.test_sam_components import TinySegmenter
from tests.test_sam_lora import tiny_segmenter
from tests.test_sam_main import check_best_checkpoint_and_early_stop, read_jsonl, run
from util.sam.metrics import segmentation_loss


def tiny_images(n=2, seed=1):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, 1024, 1024, generator=generator)
    labels = (torch.rand(n, 2, 256, 256, generator=generator) > 0.5).float()
    return images, labels


class PGPModuleTests(unittest.TestCase):
    def test_prompt_decomposition_and_initialization(self):
        torch.manual_seed(0)
        prompt = PGPPrompt(64, 256, rank=4)
        self.assertEqual({n for n, _ in prompt.named_parameters()}, {'U', 'V', 'sigma'})
        torch.testing.assert_close(prompt('global'), prompt.sigma)
        torch.testing.assert_close(prompt('personal'), prompt.sigma + prompt.U @ prompt.V)
        self.assertAlmostEqual(float(prompt.sigma.detach().std()), 0.02, delta=0.002)

    def test_modes_on_tiny_sam(self):
        torch.manual_seed(0)
        model = tiny_segmenter().eval()
        reference = copy.deepcopy(model)
        inject_sam_pgp(model, num_tokens=3, decoder_tokens=2, rank=2)
        self.assertTrue(all(isinstance(b, PGPBlock) for b in model.image_encoder.blocks))
        self.assertIsInstance(model.mask_decoder, PGPMaskDecoder)
        images, _ = tiny_images()

        # global 模式下每层就是只用 sigma 的 prompt（与 FedVPT 的 block 前向相同）
        block = model.image_encoder.blocks[0]
        x = torch.randn(1, 64, 64, 32)
        set_prompt_mode(model, 'global')
        torch.testing.assert_close(block(x), prompted_block_forward(block.block, x, block.prompt.sigma))

        captured = {}
        original = model.mask_decoder.decoder.predict_masks

        def capture(**kwargs):
            captured['sparse'] = kwargs['sparse_prompt_embeddings']
            return original(**kwargs)

        outputs = {}
        with torch.no_grad(), patch.object(model.mask_decoder.decoder, 'predict_masks', side_effect=capture):
            for mode in ('none', 'global', 'personal'):
                set_prompt_mode(model, mode)
                outputs[mode] = model(images)
                outputs[mode + '_tokens'] = pop_mask_tokens(model)
                outputs[mode + '_sparse'] = captured['sparse']
        # none：就是冻结的零提示 SAM，解码器没有额外 token
        self.assertEqual(outputs['none_sparse'].shape, (2, 0, 256))
        reference_tokens = {}
        reference.mask_decoder.transformer.register_forward_hook(
            lambda m, i, o: reference_tokens.update(tokens=o[0][:, 1:5]))
        with torch.no_grad():
            torch.testing.assert_close(outputs['none'], reference(images), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(outputs['none_tokens'], reference_tokens['tokens'].flatten(1), rtol=1e-4, atol=1e-4)
        # global 只接 sigma，personal 接 sigma + UV；三种模式的输出互不相同
        torch.testing.assert_close(outputs['global_sparse'][0], model.mask_decoder.prompt.sigma.detach())
        torch.testing.assert_close(outputs['personal_sparse'][0], model.mask_decoder.prompt('personal').detach())
        self.assertEqual(outputs['personal_tokens'].shape, (2, 4 * 256))
        self.assertFalse(torch.allclose(outputs['global'], outputs['personal']))
        self.assertFalse(torch.allclose(outputs['none'], outputs['global']))
        with self.assertRaisesRegex(RuntimeError, 'no mask token'):
            pop_mask_tokens(model)

    def test_trainable_scope_and_real_vit_b_count(self):
        torch.manual_seed(0)
        model = inject_sam_pgp(tiny_segmenter(), num_tokens=3, decoder_tokens=2, rank=2)
        depth = len(model.image_encoder.blocks)
        expected = {f'image_encoder.blocks.{i}.prompt.{p}' for i in range(depth) for p in ('U', 'V', 'sigma')}
        expected |= {f'mask_decoder.prompt.{p}' for p in ('U', 'V', 'sigma')} | {'head.weight', 'head.bias'}
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad}, expected)

        model = inject_sam_pgp(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2), 8, 8, rank=4)
        trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(sum(v for n, v in trainable.items() if n.endswith('.sigma')), 12 * 8 * 768 + 8 * 256)
        self.assertEqual(sum(v for n, v in trainable.items() if is_private(n)),
                         12 * (8 * 4 + 4 * 768) + (8 * 4 + 4 * 256))
        self.assertEqual(sum(trainable.values()), 114_090)


class ContrastiveTests(unittest.TestCase):
    def test_matches_official_formula(self):
        generator = torch.Generator().manual_seed(0)
        f0, fs, f = (torch.randn(5, 12, generator=generator) for _ in range(3))
        # trainers/fedpgp.py：特征先归一化，CosineSimilarity(dim=-1)，logits/temp 后对第 0 类做交叉熵
        cos = torch.nn.CosineSimilarity(dim=-1)
        f0n, fsn, fn = (t / t.norm(dim=-1, keepdim=True) for t in (f0, fs, f))
        logits = torch.cat((cos(f0n, fsn).reshape(-1, 1), cos(fsn, fn).reshape(-1, 1)), dim=1) / 0.5
        expected = F.cross_entropy(logits, torch.zeros(5, dtype=torch.long))
        torch.testing.assert_close(pgp_contrastive(f0, fs, f, 0.5)[0], expected)


def make_method(**overrides):
    args = dict(device='cpu', lr=1e-3, weight_decay=5e-4, prompt_tokens=3, decoder_prompt_tokens=2, pgp_rank=2,
                pgp_mu=1.0, pgp_temp=0.5, iters=2, num_classes=2, sam_checkpoint=None)
    args.update(overrides)
    torch.manual_seed(0)
    with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
        return FedPGPSAM(SimpleNamespace(**args), {0: 3, 2: 1})


class TwoPassGradientTests(unittest.TestCase):
    def test_two_pass_equals_joint_backward(self):
        method = make_method()
        model = method.model.train()
        method.load_client(0)
        with torch.no_grad():   # 让 B 之外的 U V 也有明显作用
            for name, param in model.named_parameters():
                if is_private(name):
                    param.mul_(20)
        images, labels = tiny_images()
        params = [p for p in model.parameters() if p.requires_grad]

        class NoStep:
            param_groups = []

            def zero_grad(self, set_to_none=True):
                model.zero_grad(set_to_none=set_to_none)

            def step(self):
                pass

        loss = method.train_step(images, labels, NoStep(), 0, 0, 1)
        two_pass = [p.grad.clone() for p in params]

        model.zero_grad(set_to_none=True)
        set_prompt_mode(model, 'none')
        with torch.no_grad():
            model(images)
            h0 = pop_mask_tokens(model)
        set_prompt_mode(model, 'global')
        model(images)
        h_global = pop_mask_tokens(model)
        set_prompt_mode(model, 'personal')
        logits = model(images)
        h_personal = pop_mask_tokens(model)
        joint = segmentation_loss(logits, labels) + pgp_contrastive(h0, h_global, h_personal, 0.5)[0]
        joint.backward()
        self.assertAlmostEqual(loss, joint.item(), places=5)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        for name, got, param in zip(names, two_pass, params):
            torch.testing.assert_close(got, param.grad, rtol=1e-4, atol=1e-8, msg=name)
            self.assertGreater(float(got.abs().sum()), 0.0, name)


class FedPGPMethodTests(unittest.TestCase):
    def test_recipe_split_aggregation_and_models(self):
        method = make_method(lr=0.05)
        optimizer = method.make_optimizer()
        self.assertIs(type(optimizer), torch.optim.SGD)
        self.assertEqual((optimizer.defaults['lr'], optimizer.defaults['momentum'], optimizer.defaults['weight_decay'],
                          optimizer.defaults['dampening'], optimizer.defaults['nesterov']), (0.05, 0.9, 5e-4, 0, False))
        trainable = {n for n, p in method.model.named_parameters() if p.requires_grad}
        private = set(method.private_states[0])
        self.assertEqual(set(method.global_state) | private, trainable)
        self.assertEqual(private, {n for n in trainable if n.endswith(('.U', '.V'))})

        updates = {}
        original = FedPGPSAM.collect_update

        def record(self, client_id, update):
            updates[client_id] = copy.deepcopy(update)
            original(self, client_id, update)

        loaders = {}
        for c, seed in ((0, 3), (2, 4)):
            images, labels = tiny_images(2, seed)
            loaders[c] = DataLoader(TensorDataset(images, labels), batch_size=1)
        with patch.object(FedPGPSAM, 'collect_update', record):
            losses = {c: method.client_train(c, loader, 0) for c, loader in loaders.items()}
        method.server_aggre()
        # sigma 与输出头按样本数 3:1 聚合；U、V 留在各客户端，彼此不同
        for name, value in method.global_state.items():
            torch.testing.assert_close(value, 0.75 * updates[0][name] + 0.25 * updates[2][name])
        for c in (0, 2):
            for name, value in method.private_states[c].items():
                torch.testing.assert_close(value, updates[c][name])
        u_name = 'mask_decoder.prompt.U'
        self.assertFalse(torch.equal(method.private_states[0][u_name], method.private_states[2][u_name]))
        shared = sum(v.numel() * 4 for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {0: (shared, shared), 2: (shared, shared)})
        self.assertFalse(hasattr(method, 'evaluation_payloads'))

        for c, loss in losses.items():
            parts = method.last_components[c]
            self.assertEqual(tuple(parts), LOSS_COMPONENTS)
            self.assertAlmostEqual(loss, parts['segmentation'] + parts['contrastive'], places=5)

        # G：只用 sigma，任何客户端的 U、V 都不影响输出；P：广播的 sigma 加本客户端的 U、V
        images, _ = tiny_images(1, 5)
        model = method.global_model()
        with torch.no_grad():
            g_out = model(images)
            for name, param in model.named_parameters():
                if is_private(name):
                    param.add_(1.0)
            torch.testing.assert_close(model(images), g_out)
        params = dict(method.model.named_parameters())
        method.personal_model(2)
        for name, value in {**method.global_state, **method.private_states[2]}.items():
            torch.testing.assert_close(params[name].detach(), value)
        self.assertEqual(method.model.mask_decoder.prompt_mode, 'personal')

        state = copy.deepcopy(method.state_dict())
        method.client_train(0, loaders[0], 1)
        method.load_state_dict(state)
        for name, value in state['private_states'][0].items():
            torch.testing.assert_close(method.private_states[0][name], value)


class TinyPGPSegmenter(TinySegmenter):
    """主循环用的替身：一组 2×4 的 PGP prompt 加到 1×1 卷积特征上，mask token 表征取特征的空间均值。"""

    def __init__(self):
        super().__init__()
        self.prompt = PGPPrompt(2, 4, rank=1)
        self.prompt_mode = 'personal'
        self.mask_tokens_out = None

    def forward(self, images):
        feats = torch.relu(self.encoder(images))
        if self.prompt_mode != 'none':
            feats = feats + self.prompt(self.prompt_mode).sum(0).view(1, -1, 1, 1)
        self.mask_tokens_out = feats.mean(dim=(2, 3)).unsqueeze(1)
        return self.head(feats)


def run_pgp(save_path, *extra):
    with patch.object(FedPGPSAM, 'build_model', lambda self, args: TinyPGPSegmenter()):
        return run(save_path, '--alg', 'fedpgp_sam', '--lr', '0.05', *extra)


class FedPGPMainLoopTests(unittest.TestCase):
    def test_best_checkpoint_and_early_stop_are_separate(self):
        check_best_checkpoint_and_early_stop(self, run_pgp)

    def test_components_personal_models_and_resume(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            prefix, full = run_pgp(os.path.join(tmp, 'full'), *common)
            self.assertTrue(any(e['P_val'] != e['G_val'] for e in read_jsonl(prefix + '_evals.jsonl')))
            for record in read_jsonl(prefix + '_rounds.jsonl'):
                self.assertEqual(set(record['components']), set(record['loss']))
                for c, parts in record['components'].items():
                    self.assertAlmostEqual(record['loss'][c], parts['segmentation'] + parts['contrastive'], places=5)
            original = FedPGPSAM.client_train

            def crash_in_round_5(self, client_id, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(FedPGPSAM, 'client_train', crash_in_round_5):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_pgp(os.path.join(tmp, 'crash'), *common)
            _, resumed = run_pgp(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_fingerprints(self):
        args = _legacy_args(['--alg', 'fedpgp_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.prompt_tokens, args.decoder_prompt_tokens, args.pgp_rank,
                          args.pgp_mu, args.pgp_temp), (1e-3, 5e-4, 8, 8, 4, 1.0, 0.5))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedpgp_sam')
        for flags in (['--pgp_rank', '8'], ['--pgp_mu', '0.5'], ['--pgp_temp', '1'], ['--prompt_tokens', '16']):
            other = _legacy_args(['--alg', 'fedpgp_sam', *flags])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))
        # 其他方法忽略 FedPGP 参数，指纹不变
        for alg in ('fedvpt_sam', 'fedavglora_sam'):
            base = _legacy_args(['--alg', alg])
            with_pgp = _legacy_args(['--alg', alg, '--pgp_rank', '8', '--pgp_mu', '0.5'])
            self.assertEqual(main_sam.experiment_fingerprint(base, 1), main_sam.experiment_fingerprint(with_pgp, 1))



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
