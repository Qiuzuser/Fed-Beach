#!/usr/bin/env python3

import importlib.util
import copy
import tempfile
import threading
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from alg.fedavglora_vlm import fedavglora_vlm


ROOT = Path(__file__).resolve().parents[1]


def _load_llava_med():
    transformers = types.ModuleType('transformers')
    transformers.AutoTokenizer = object
    transformers.AutoConfig = object

    llava = types.ModuleType('llava')
    llava.__path__ = []
    llava_model = types.ModuleType('llava.model')
    llava_model.LlavaMistralForCausalLM = object
    llava_constants = types.ModuleType('llava.constants')
    llava_constants.IMAGE_TOKEN_INDEX = -200
    llava_constants.IGNORE_INDEX = -100
    llava_constants.DEFAULT_IMAGE_TOKEN = '<image>'
    llava_conversation = types.ModuleType('llava.conversation')
    llava_conversation.conv_templates = {}
    llava_mm_utils = types.ModuleType('llava.mm_utils')
    llava_mm_utils.tokenizer_image_token = object
    llava_mm_utils.process_images = object

    stubs = {
        'transformers': transformers,
        'llava': llava,
        'llava.model': llava_model,
        'llava.constants': llava_constants,
        'llava.conversation': llava_conversation,
        'llava.mm_utils': llava_mm_utils,
    }
    spec = importlib.util.spec_from_file_location(
        '_test_llava_med', ROOT / 'network' / 'llava_med.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


llava_med = _load_llava_med()


class DummyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(self, name, nn.Linear(4, 4, bias=False))


class DummyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            setattr(self, name, nn.Linear(4, 4, bias=False))
        self.other = nn.Linear(4, 4, bias=False)


class DummyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = DummyAttention()
        self.mlp = DummyMLP()


class DummyMistral(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([DummyLayer() for _ in range(n_layers)])
        self.mm_projector = nn.Sequential(
            nn.Linear(4, 4), nn.GELU(), nn.Linear(4, 4))
        self.vision_tower = nn.Linear(4, 4)


class DummyHFModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = DummyMistral()


class FedAvgLoRAArchitectureTests(unittest.TestCase):
    def test_fedavg_mode_trains_seven_targets_and_connector_only(self):
        wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
        nn.Module.__init__(wrapper)
        wrapper.hf_model = DummyHFModel()

        wrapper._apply_mode('fedavglora', 2, 4.0)

        targets = {
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
        }
        for layer in wrapper.hf_model.model.layers:
            modules = {
                name: getattr(layer.self_attn, name)
                for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')
            }
            modules.update({
                name: getattr(layer.mlp, name)
                for name in ('gate_proj', 'up_proj', 'down_proj')
            })
            self.assertEqual(set(modules), targets)
            for module in modules.values():
                self.assertIsInstance(module, llava_med._LoRALinear)
                self.assertFalse(module.linear.weight.requires_grad)
                self.assertTrue(module.lora_A.requires_grad)
                self.assertTrue(module.lora_B.requires_grad)

        self.assertTrue(all(
            parameter.requires_grad
            for parameter in wrapper.hf_model.model.mm_projector.parameters()
        ))
        self.assertFalse(any(
            parameter.requires_grad
            for parameter in wrapper.hf_model.model.vision_tower.parameters()
        ))
        self.assertFalse(
            wrapper.hf_model.model.layers[0].mlp.other.weight.requires_grad)

    def test_retired_model_modes_are_rejected(self):
        for mode in ('lora', 'ffalora', 'zeroshot', 'fedpeptao', 'adapter', 'bitfit', 'surgical', 'fedselect'):
            wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
            nn.Module.__init__(wrapper)
            wrapper.hf_model = DummyHFModel()
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'Unsupported VLM mode'):
                wrapper._apply_mode(mode, 2, 4.0)

    def test_fedavg_aggregates_connector_and_both_lora_factors(self):
        algorithm = fedavglora_vlm.__new__(fedavglora_vlm)
        nn.Module.__init__(algorithm)
        algorithm.args = SimpleNamespace(n_clients=2)
        algorithm.args.train_sample_counts = [1, 3]
        algorithm.client_adapters = [
            {
                'model.mm_projector.weight': torch.tensor([1.0]),
                'layer.lora_A': torch.tensor([2.0]),
                'layer.lora_B': torch.tensor([3.0]),
            },
            {
                'model.mm_projector.weight': torch.tensor([3.0]),
                'layer.lora_A': torch.tensor([4.0]),
                'layer.lora_B': torch.tensor([5.0]),
            },
        ]
        algorithm.server_adapter = copy.deepcopy(algorithm.client_adapters[0])

        algorithm.server_aggre()

        expected = {
            'model.mm_projector.weight': 2.5,
            'layer.lora_A': 3.5,
            'layer.lora_B': 4.5,
        }
        for key, value in expected.items():
            self.assertEqual(algorithm.server_adapter[key].item(), value)
            self.assertEqual(algorithm.client_adapters[0][key].item(), value)
            self.assertEqual(algorithm.client_adapters[1][key].item(), value)

    def test_missing_target_and_incomplete_checkpoint_are_rejected(self):
        wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
        nn.Module.__init__(wrapper)
        wrapper.hf_model = DummyHFModel()
        wrapper.mode = 'fedavglora'
        wrapper._apply_mode('fedavglora', 2, 1.)
        state = wrapper.trainable_state_dict()
        state.pop('model.mm_projector.0.bias')
        with self.assertRaisesRegex(ValueError, 'missing='):
            wrapper.load_trainable_state_dict(state)
        bad = DummyMistral()
        del bad.layers[1].mlp.gate_proj
        with self.assertRaisesRegex(ValueError, 'Layer 1 missing LoRA targets'):
            llava_med._inject_lora(bad, 2, 1., target_modules=llava_med._FEDAVG_LORA_TARGETS)

    def test_matches_official_lora_outputs_and_gradients_with_dropout(self):
        source = Path('/data/zlh/code/CLIP/CLIP-LoRA/loralib/layers.py')
        if not source.is_file():
            self.skipTest('optional official CLIP-LoRA checkout is unavailable')
        spec = importlib.util.spec_from_file_location('_official_clip_lora', source)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        torch.manual_seed(31)
        base = nn.Linear(5, 7)
        actual = llava_med._LoRALinear(copy.deepcopy(base), 2, 1., dropout=.25,
                                        rank_stabilized=True)
        official = reference.LinearLoRA(copy.deepcopy(base), r=2, lora_alpha=1,
                                         dropout_rate=.25)
        with torch.no_grad():
            actual.lora_B.normal_()
            official.w_lora_A.copy_(actual.lora_A)
            official.w_lora_B.copy_(actual.lora_B)
        self.assertAlmostEqual(actual.scale, 1 / 2 ** .5)
        x = torch.randn(3, 4, 5)
        # Both merge/unmerge evaluation and train dropout must remain equivalent.
        for training in (True, False, True):
            actual.train(training)
            official.train(training)
            torch.manual_seed(47)
            y = actual(x)
            torch.manual_seed(47)
            expected = official(x)
            torch.testing.assert_close(y, expected, atol=2e-6, rtol=2e-6)
            if training:
                actual.zero_grad()
                official.zero_grad()
                y.square().mean().backward()
                expected.square().mean().backward()
                torch.testing.assert_close(actual.lora_A.grad, official.w_lora_A.grad)
                torch.testing.assert_close(actual.lora_B.grad, official.w_lora_B.grad)
                self.assertIsNone(actual.linear.weight.grad)

    def test_single_vlm_entry_uses_shared_protocol(self):
        job = (ROOT / 'run_vlm_benchmark.sh').read_text()
        required = (
            'main_vlm.py', 'BATCH=16', 'ITERS=200', 'LOCAL_EPOCHS=1',
            'EVAL_EVERY=5', 'PATIENCE=8', 'MIN_TRAIN_ROUNDS=50',
        )
        for setting in required:
            self.assertIn(setting, job)
        self.assertFalse((ROOT / 'slurm' / 'job_vlm_fedlora.sh').exists())
        self.assertFalse((ROOT / 'slurm' / 'job_vlm.sh').exists())
        self.assertFalse((ROOT / 'slurm' / 'submit_all_vlm.sh').exists())


class TinyVLM(nn.Module):
    """CPU loss model exercising the real local training/optimizer lifecycle."""
    def __init__(self):
        super().__init__()
        self.hf_model = nn.Linear(2, 1)

    def forward_loss(self, images, questions, answers, device):
        return (self.hf_model(images) - answers).square().mean()

    def trainable_state_dict(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    def load_trainable_state_dict(self, state):
        self.load_state_dict(state, strict=True)

    def count_trainable_params(self):
        n = sum(p.numel() for p in self.parameters())
        return n, n


def cpu_algorithm():
    algorithm = fedavglora_vlm.__new__(fedavglora_vlm)
    nn.Module.__init__(algorithm)
    algorithm.args = SimpleNamespace(
        alg='fedavglora_vlm', n_clients=2, train_sample_counts=[1, 3],
        lr=2e-4, weight_decay=.01, adam_beta1=.9, adam_beta2=.999,
        adam_epsilon=1e-8, lora_r=2, lora_alpha=1., lora_dropout=.25,
        lora_eta_min=1e-6, iters=4, local_epochs=1)
    algorithm.n_gpus = 1
    algorithm.gpu_models = {0: TinyVLM()}
    opt = algorithm._make_optimizer(algorithm.gpu_models[0].parameters())
    algorithm.gpu_optimizers = {0: opt}
    algorithm.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    algorithm.client_scheduler_states = [None, None]
    state = algorithm.gpu_models[0].trainable_state_dict()
    algorithm.server_adapter = copy.deepcopy(state)
    algorithm.client_adapters = [copy.deepcopy(state) for _ in range(2)]
    algorithm.gpu_locks = {0: threading.Lock()}
    algorithm._efficiency_lock = threading.Lock()
    algorithm._upload_bytes = algorithm._download_bytes = algorithm._evaluation_upload_bytes = 0
    algorithm._client_peak_memory_bytes = [0, 0]
    algorithm._efficiency_complete = True
    algorithm.early_stop_ref = .5
    algorithm._start_memory_tracking = lambda gpu_id: []
    algorithm._finish_memory_tracking = lambda cid, devices: None
    return algorithm


class FedAvgLoRAOptimizerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        batch = (torch.tensor([[.2, .7], [.6, -.1]]), [], torch.tensor([[.4], [-.2]]))
        self.loaders = [[batch], [batch, batch]]

    def test_shared_gpu_matches_independent_client_optimizers_across_rounds(self):
        alg = cpu_algorithm()
        refs = [copy.deepcopy(alg.gpu_models[0]) for _ in range(2)]
        opts = [alg._make_optimizer(m.parameters()) for m in refs]
        schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, 4 * len(loader), eta_min=1e-6) for opt, loader in zip(opts, self.loaders)]
        from util.train_vlm import train_vlm
        for round_idx in range(4):
            for cid in range(2):
                refs[cid].load_trainable_state_dict(alg.client_adapters[cid])
                train_vlm(refs[cid], self.loaders[cid], opts[cid], 'cpu',
                          scheduler=schedules[cid], max_grad_norm=float('inf'))
                alg.client_train(cid, self.loaders[cid], round_idx)
                for name, value in refs[cid].trainable_state_dict().items():
                    torch.testing.assert_close(value, alg.client_adapters[cid][name], rtol=0, atol=0)
                saved = alg.client_opt_states[cid]
                steps = [int(v['step']) for v in saved['state'].values()]
                self.assertEqual(steps, [(round_idx + 1) * len(self.loaders[cid])] * 2)
                self.assertEqual(saved['param_groups'][0]['lr'], schedules[cid].get_last_lr()[0])
            alg.server_aggre()
        self.assertAlmostEqual(alg.client_opt_states[0]['param_groups'][0]['lr'], 1e-6)
        self.assertAlmostEqual(alg.client_opt_states[1]['param_groups'][0]['lr'], 1e-6)

    def test_empty_state_clears_previous_client_and_cpu_snapshots_do_not_alias(self):
        alg = cpu_algorithm()
        alg.client_train(0, self.loaders[0], 0)
        saved = copy.deepcopy(alg.client_opt_states[0])
        alg._load_client_to_gpu(0, 0)
        opt = alg.gpu_optimizers[0]
        for s in opt.state.values():
            s['exp_avg'].add_(100)
        for k, s in saved['state'].items():
            torch.testing.assert_close(s['exp_avg'], alg.client_opt_states[0]['state'][k]['exp_avg'])
        alg._load_client_to_gpu(1, 0)
        self.assertEqual(len(opt.state), 0)
        self.assertEqual(opt.param_groups[0]['lr'], alg.args.lr)

    def test_checkpoint_resume_preserves_updates_schedule_and_rng(self):
        from util.evalandprint_vlm import save_vlm_checkpoint, load_vlm_resume, _last_ckpt
        alg = cpu_algorithm()
        for cid in range(2):
            alg.client_train(cid, self.loaders[cid], 0)
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'fedlora.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            expected_random = torch.rand(3)
            for cid in range(2):
                alg.client_train(cid, self.loaders[cid], 1)
            alg.server_aggre()
            restored = cpu_algorithm()
            state = load_vlm_resume(restored, path)
            self.assertEqual(state['start_iter'], 1)
            torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)
            for cid in range(2):
                restored.client_train(cid, self.loaders[cid], 1)
            restored.server_aggre()
            for k in alg.server_adapter:
                torch.testing.assert_close(alg.server_adapter[k], restored.server_adapter[k], rtol=0, atol=0)
            self.assertEqual(alg.client_scheduler_states, restored.client_scheduler_states)
            self.assertEqual(alg.efficiency_state_dict(), restored.efficiency_state_dict())
            # Reject old weights-only state even if its fingerprint were copied.
            ckpt = torch.load(_last_ckpt(path), weights_only=False)
            del ckpt['training_state']
            torch.save(ckpt, _last_ckpt(path))
            with self.assertRaisesRegex(ValueError, 'optimizer/scheduler/RNG'):
                load_vlm_resume(restored, path)

    def test_invalid_sample_counts_and_changed_schedule_are_rejected(self):
        alg = cpu_algorithm()
        alg.args.train_sample_counts = [1, 0]
        with self.assertRaisesRegex(ValueError, 'positive training counts'):
            alg.server_aggre()
        alg.args.train_sample_counts = [1, 3]
        alg.client_train(0, self.loaders[0], 0)
        with self.assertRaisesRegex(ValueError, 'scheduler progress'):
            alg.client_train(0, self.loaders[1], 1)

    def test_cli_recipe_and_other_method_defaults(self):
        # Parse CLI defaults in isolation.
        from alg.algs_vlm import VLM_ALGORITHMS
        registry = types.ModuleType('alg.algs_vlm')
        registry.get_vlm_algorithm = object
        registry.VLM_ALGORITHMS = VLM_ALGORITHMS
        spec = importlib.util.spec_from_file_location('_test_main_vlm_lora', ROOT / 'main_vlm.py')
        main = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'alg.algs_vlm': registry}):
            spec.loader.exec_module(main)
        parse_args = main.parse_args
        args = parse_args(['--alg', 'fedavglora_vlm'])
        self.assertEqual((args.lora_r, args.lora_alpha, args.lora_dropout), (16, 1., .25))
        self.assertEqual((args.lr, args.weight_decay, args.lora_eta_min), (2e-4, .01, 1e-6))
        self.assertEqual((args.batch, args.local_epochs, args.iters), (16, 1, 200))
        self.assertEqual((args.adam_beta1, args.adam_beta2, args.adam_epsilon), (.9, .999, 1e-8))
        self.assertEqual(args.warmup_ratio, 0)
        args = parse_args(['--alg', 'fedsalora_vlm'])
        self.assertEqual((args.lora_r, args.lora_alpha, args.weight_decay), (8, 16., 0.))


if __name__ == '__main__':
    unittest.main()
