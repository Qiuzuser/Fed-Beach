"""Adapter-SAM 的插入位置、源代码配方、客户端 Adam 连续性及选模/续训回归。"""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedavgadapter_sam import FedAvgAdapterSAM
from network.SAM import sam_seg
from network.SAM.sam_adapter import (AdapterEncoderBlock, AdapterTwoWayAttentionBlock,
                                 BottleneckAdapter, inject_sam_adapter)
from network.SAM.segment_anything.modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer
from network.SAM.segment_anything.modeling.transformer import TwoWayAttentionBlock
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_main import read_jsonl, run

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'archive/reference/SAM/code/Adapter/FedFMS/models/sam/modeling/common.py'


def small_segmenter():
    def build(checkpoint=None):
        return Sam(
            image_encoder=ImageEncoderViT(img_size=64, patch_size=16, embed_dim=32, depth=2,
                                          num_heads=2, mlp_ratio=2, out_chans=32, use_rel_pos=True,
                                          window_size=3, global_attn_indexes=[1]),
            prompt_encoder=PromptEncoder(embed_dim=32, image_embedding_size=(4, 4),
                                         input_image_size=(64, 64), mask_in_chans=8),
            mask_decoder=MaskDecoder(transformer_dim=32,
                                     transformer=TwoWayTransformer(depth=2, embedding_dim=32,
                                                                   num_heads=4, mlp_dim=64)))
    with patch.dict(sam_seg.sam_model_registry, {'vit_b': build}):
        return sam_seg.SAMSegmenter(checkpoint=None, num_classes=2)


def run_adapter(save_path, *extra):
    with patch.object(FedAvgAdapterSAM, 'build_model', lambda self, args: TinySegmenter()):
        return run(save_path, '--alg', 'fedavgadapter_sam', *extra)


class AdapterNetworkTests(unittest.TestCase):
    @unittest.skipUnless(SOURCE.is_file(), 'local FedFMS reference is not installed')
    def test_bottleneck_matches_fedfms_initialization_forward_and_gradients(self):
        spec = importlib.util.spec_from_file_location('fedfms_adapter_reference', SOURCE)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        for skip in (False, True):
            torch.manual_seed(9)
            expected = source.Adapter(32, skip_connect=skip)
            torch.manual_seed(9)
            actual = BottleneckAdapter(32, skip_connect=skip)
            for name, value in expected.state_dict().items():
                torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
            x = torch.randn(2, 3, 5, 32)
            expected(x).square().mean().backward()
            actual(x).square().mean().backward()
            torch.testing.assert_close(actual(x), expected(x), rtol=0, atol=0)
            for a, b in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    def test_zero_deltas_preserve_sam_padding_and_first_decoder_block(self):
        torch.manual_seed(5)
        original = small_segmenter().eval()
        with torch.no_grad():
            original.image_encoder.blocks[0].norm1.bias.normal_()
        adapted = inject_sam_adapter(copy.deepcopy(original)).eval()
        for module in adapted.modules():
            if isinstance(module, BottleneckAdapter):
                nn.init.zeros_(module.D_fc2.weight)
                nn.init.zeros_(module.D_fc2.bias)
        images = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(adapted(images), original(images), rtol=1e-5, atol=1e-6)

    def test_decoder_insertion_contract(self):
        torch.manual_seed(1)
        adapted = AdapterTwoWayAttentionBlock(TwoWayAttentionBlock(16, 2, mlp_dim=32), scale=0.3)
        inputs, outputs, handles = {}, {}, []
        modules = {name: getattr(adapted, name) for name in ('token_adapter', 'mlp_adapter', 'image_adapter')}
        modules.update({name: getattr(adapted.block, name) for name in
                        ('norm1', 'norm2', 'norm3', 'norm4', 'mlp',
                         'cross_attn_token_to_image', 'cross_attn_image_to_token')})
        for name, module in modules.items():
            if not name.startswith('cross_attn'):
                handles.append(module.register_forward_pre_hook(
                    lambda m, args, name=name: inputs.__setitem__(name, args[0].detach().clone())))
            handles.append(module.register_forward_hook(
                lambda m, args, out, name=name: outputs.__setitem__(name, out.detach().clone())))
        queries, keys = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
        adapted(queries, keys, torch.randn_like(queries), torch.randn_like(keys))
        for handle in handles:
            handle.remove()
        torch.testing.assert_close(inputs['token_adapter'], outputs['norm1'] + outputs['cross_attn_token_to_image'])
        torch.testing.assert_close(inputs['norm2'], outputs['token_adapter'])
        torch.testing.assert_close(inputs['mlp_adapter'], inputs['mlp'])
        torch.testing.assert_close(inputs['norm3'], outputs['norm2'] + outputs['mlp'] + 0.3 * outputs['mlp_adapter'])
        torch.testing.assert_close(inputs['image_adapter'], keys + outputs['cross_attn_image_to_token'])
        torch.testing.assert_close(inputs['norm4'], outputs['image_adapter'])

    def test_zero_prompts_and_gradients_update_only_adapters_and_head(self):
        torch.manual_seed(4)
        model = inject_sam_adapter(small_segmenter()).train()
        frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        with patch.object(model.prompt_encoder, 'forward', wraps=model.prompt_encoder.forward) as prompt:
            logits = model(torch.rand(4, 3, 64, 64))
        prompt.assert_called_once_with(points=None, boxes=None, masks=None)
        self.assertEqual(logits.shape, (4, 2, 16, 16))
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))(logits, torch.rand_like(logits))
        loss.backward()
        for module in model.modules():
            if isinstance(module, BottleneckAdapter):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0)
        optimizer.step()
        for name, p in model.named_parameters():
            self.assertEqual(p.dtype, torch.float32)
            if name in frozen:
                self.assertIsNone(p.grad, name)
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)

    def test_real_vit_b_placement_budget_and_trainable_scope(self):
        with torch.device('meta'):
            model = inject_sam_adapter(sam_seg.SAMSegmenter(checkpoint=None, num_classes=2))
        self.assertEqual(sum(isinstance(m, BottleneckAdapter) for m in model.modules()), 30)
        self.assertEqual(len(model.image_encoder.blocks), 12)
        self.assertTrue(all(isinstance(b, AdapterEncoderBlock) for b in model.image_encoder.blocks))
        self.assertEqual(len(model.mask_decoder.transformer.layers), 2)
        self.assertTrue(all(isinstance(b, AdapterTwoWayAttentionBlock)
                            for b in model.mask_decoder.transformer.layers))
        allowed = {id(p) for m in model.modules() if isinstance(m, BottleneckAdapter) for p in m.parameters()}
        allowed.update(id(p) for p in model.head.parameters())
        self.assertEqual({id(p) for p in model.parameters() if p.requires_grad}, allowed)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 7_299_466)
        self.assertEqual(model.reference_params, 93_735_472)


class AdapterFederationTests(unittest.TestCase):
    def test_weighted_aggregation_and_client_adam_match_independent_training(self):
        torch.manual_seed(1)
        args = _legacy_args(['--alg', 'fedavgadapter_sam', '--device', 'cpu'])
        with patch.object(FedAvgAdapterSAM, 'build_model', lambda self, args: TinySegmenter()):
            method = FedAvgAdapterSAM(args, {0: 2, 1: 6})
        models = {c: copy.deepcopy(method.model) for c in (0, 1)}
        optimizers = {c: torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-4)
                      for c, m in models.items()}
        loaders = {c: DataLoader(tiny_dataset(n, seed=c), batch_size=2) for c, n in ((0, 2), (1, 6))}
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))
        for round_idx in range(3):
            updates = {}
            for c in (0, 1):
                params = dict(models[c].named_parameters())
                with torch.no_grad():
                    for name, value in method.global_state.items():
                        params[name].copy_(value)
                for images, labels in loaders[c]:
                    optimizers[c].zero_grad(set_to_none=True)
                    criterion(models[c](images), labels).backward()
                    optimizers[c].step()
                updates[c] = {n: p.detach().clone() for n, p in params.items() if p.requires_grad}
                method.client_train(c, loaders[c], round_idx)
                for state in method.optimizer_states[c]['state'].values():
                    self.assertEqual(int(state['step']), (round_idx + 1) * len(loaders[c]))
                    self.assertTrue(all(not torch.is_tensor(v) or v.device.type == 'cpu' for v in state.values()))
            method.server_aggre()
            for name, value in method.global_state.items():
                torch.testing.assert_close(value, 0.25 * updates[0][name] + 0.75 * updates[1][name],
                                           rtol=1e-6, atol=1e-8)
        self.assertFalse(method.has_private_params)
        self.assertIs(method.personal_model(0), method.global_model())
        payload = 4 * sum(v.numel() for v in method.global_state.values())
        self.assertEqual(method.communication_payloads(), {0: (payload, payload), 1: (payload, payload)})

    def test_recipe_and_existing_run_fingerprints(self):
        args = _legacy_args(['--alg', 'fedavgadapter_sam'])
        self.assertEqual((args.lr, args.weight_decay, args.adapter_mlp_ratio, args.adapter_scale,
                          args.adapter_pos_weight), (1e-4, 0, 0.25, 0.5, 2))
        self.assertEqual((args.batch, args.eval_every, args.patience, args.min_train_rounds), (4, 5, 8, 50))
        self.assertEqual(args.save_path, './result/SAM/nuclei_70_10_20/sam/fedavgadapter_sam')
        for flags in (['--adapter_mlp_ratio', '0.125'], ['--adapter_scale', '1'], ['--adapter_pos_weight', '1']):
            other = _legacy_args(['--alg', 'fedavgadapter_sam', *flags])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 1), main_sam.experiment_fingerprint(other, 1))
        base = _legacy_args(['--alg', 'fedavg_sam'])
        unchanged = _legacy_args(['--alg', 'fedavg_sam', '--adapter_scale', '1'])
        self.assertEqual(main_sam.experiment_fingerprint(base, 1), main_sam.experiment_fingerprint(unchanged, 1))

    def test_actual_patience_minimum_and_best_validation_test_snapshot(self):
        evaluations = []

        def evaluate(method, *unused):
            index = len(evaluations)
            x = [0.5, 0.5004][index] if index < 2 else 0.49 - 0.01 * index
            g, u = 0.2 + 0.01 * index, 0.9 - 0.02 * index
            metrics = {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': g, 'A_P': g, 'A_U': u,
                       'O_bar': (2 * g + u) / 3,
                       'details': {k: {} for k in ('G_val', 'P_val', 'G_test', 'P_test', 'U')}}
            evaluations.append(metrics)
            return metrics

        with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', evaluate):
            prefix, result = run_adapter(tmp)
            self.assertEqual((result['best_round'], result['stopped_round']), (10, 50))
            self.assertTrue(result['stopped_early'])
            self.assertEqual(len(evaluations), 10)
            for key in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar'):
                self.assertEqual(result[key], evaluations[1][key], key)
            best = torch.load(prefix + '.pth', weights_only=False)
            last = torch.load(prefix + '_last.pth', weights_only=False)
            self.assertEqual((best['round'], last['round']), (10, 50))
            self.assertIn('optimizer_states', last['method'])
            self.assertEqual(result['efficiency_at_best']['completed_rounds'], 10)
            self.assertEqual(result['efficiency_at_stop']['completed_rounds'], 50)

    def test_optimizer_and_best_snapshot_resume_match_uninterrupted_run(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run_adapter(os.path.join(tmp, 'full'), *common)
            original = FedAvgAdapterSAM.client_train

            def crash(self, client, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client, loader, round_idx)

            with patch.object(FedAvgAdapterSAM, 'client_train', crash):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run_adapter(os.path.join(tmp, 'crash'), *common)
            resumed_prefix, resumed = run_adapter(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)
            self.assertEqual([x['loss'] for x in read_jsonl(full_prefix + '_rounds.jsonl')],
                             [x['loss'] for x in read_jsonl(resumed_prefix + '_rounds.jsonl')])
            full_state = torch.load(full_prefix + '_last.pth', weights_only=False)['method']
            resumed_state = torch.load(resumed_prefix + '_last.pth', weights_only=False)['method']
            for name, value in full_state['global_state'].items():
                torch.testing.assert_close(resumed_state['global_state'][name], value, rtol=0, atol=0)
            for client, state in full_state['optimizer_states'].items():
                for param, values in state['state'].items():
                    for key, value in values.items():
                        torch.testing.assert_close(resumed_state['optimizer_states'][client]['state'][param][key],
                                                   value, rtol=0, atol=0)



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
