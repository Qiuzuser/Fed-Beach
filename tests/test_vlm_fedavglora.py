#!/usr/bin/env python3

import importlib.util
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

    def test_other_lora_modes_remain_qv_only(self):
        for mode, train_a in (('lora', True), ('ffalora', False)):
            wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
            nn.Module.__init__(wrapper)
            wrapper.hf_model = DummyHFModel()
            wrapper._apply_mode(mode, 2, 4.0)

            layer = wrapper.hf_model.model.layers[0]
            self.assertIsInstance(layer.self_attn.q_proj, llava_med._LoRALinear)
            self.assertIsInstance(layer.self_attn.v_proj, llava_med._LoRALinear)
            self.assertIsInstance(layer.self_attn.k_proj, nn.Linear)
            self.assertIsInstance(layer.self_attn.o_proj, nn.Linear)
            self.assertIsInstance(layer.mlp.gate_proj, nn.Linear)
            self.assertEqual(
                layer.self_attn.q_proj.lora_A.requires_grad, train_a)
            self.assertTrue(layer.self_attn.q_proj.lora_B.requires_grad)

    def test_fedavg_aggregates_connector_and_both_lora_factors(self):
        algorithm = fedavglora_vlm.__new__(fedavglora_vlm)
        nn.Module.__init__(algorithm)
        algorithm.args = SimpleNamespace(n_clients=2)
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

        algorithm.server_aggre()

        expected = {
            'model.mm_projector.weight': 2.0,
            'layer.lora_A': 3.0,
            'layer.lora_B': 4.0,
        }
        for key, value in expected.items():
            self.assertEqual(algorithm.server_adapter[key].item(), value)
            self.assertEqual(algorithm.client_adapters[0][key].item(), value)
            self.assertEqual(algorithm.client_adapters[1][key].item(), value)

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


if __name__ == '__main__':
    unittest.main()
