"""CPU regressions for full VLM FedAvg; no pretrained weights or GPU required."""

import copy
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from tests.test_vlm_fedavglora import llava_med
from tests.test_vlm_metrics import FakeAlgorithm
from alg.VLM.fedavg_vlm import fedavg_vlm, fullft_config, _cosine_warmup_scale
from util.vlm.legacy import parse_args
from util.vlm.evaluation import _fingerprint, save_vlm_checkpoint, load_vlm_resume
from util.vlm.training import train_vlm


class TinyVisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = TinyVisionEncoder()

    @property
    def dtype(self):
        return self.vision_tower.proj.weight.dtype

    @property
    def device(self):
        return self.vision_tower.proj.weight.device

    def feature_select(self, output):
        return output.hidden_states[-1][:, 1:]

    @torch.no_grad()
    def forward(self, images):
        return self.feature_select(self.vision_tower(images, output_hidden_states=True))


class TinyVisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, images, output_hidden_states):
        return SimpleNamespace(hidden_states=(self.proj(images),))


class TinyHF(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = TinyVisionTower()
        self.model.mm_projector = nn.Linear(4, 4)
        self.model.layers = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 8)

    def get_vision_tower(self):
        return self.model.vision_tower


def make_model():
    model = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
    nn.Module.__init__(model)
    model.hf_model = TinyHF()
    model.mode = 'fullft'
    model._apply_mode('fullft', 8, 16)
    return model


def make_algorithm():
    args = parse_args(['--alg', 'fedavg_vlm'])
    args.n_clients = 2
    args.train_sample_counts = [1, 3]
    alg = fedavg_vlm.__new__(fedavg_vlm)
    nn.Module.__init__(alg)
    alg.args = args
    alg._mode = 'fullft'
    alg.n_gpus = 1
    model = make_model()
    alg.gpu_models = {0: model}
    alg.gpu_optimizers = {0: alg._make_optimizer(model.parameters())}
    alg.server_adapter = model.trainable_state_dict()
    alg.client_adapters = [copy.deepcopy(alg.server_adapter) for _ in range(2)]
    alg.client_opt_states = [None, None]
    alg.gpu_locks = {0: threading.Lock()}
    return alg


class FullFTTests(unittest.TestCase):
    def test_vision_projector_and_llm_get_gradients(self):
        torch.manual_seed(5)
        model = make_model()
        hf = model.hf_model
        images = torch.randn(2, 3, 4)
        features = hf.model.mm_projector(hf.get_vision_tower()(images)).mean(1)
        features = features + hf.model.embed_tokens(torch.tensor([1, 2]))
        logits = hf.lm_head(hf.model.norm(hf.model.layers(features)))
        nn.functional.cross_entropy(logits, torch.tensor([0, 3])).backward()
        self.assertTrue(all(p.requires_grad for p in hf.parameters()))
        for name, p in hf.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)
        with torch.no_grad():
            self.assertFalse(hf.get_vision_tower()(images).requires_grad)

    def test_vision_list_features_match_frozen_forward(self):
        model = make_model()
        tower = model.hf_model.get_vision_tower()
        images = torch.randn(2, 3, 4)
        expected = TinyVisionTower.forward(tower, images)
        torch.testing.assert_close(tower(images), expected)
        for result, reference in zip(tower(list(images)), expected):
            torch.testing.assert_close(result.squeeze(0), reference)

    def test_checkpoints_include_vision_and_do_not_alias_cpu_parameters(self):
        model = make_model()
        state = model.trainable_state_dict()
        self.assertEqual(set(state), set(dict(model.hf_model.named_parameters())))
        vision_key = 'model.vision_tower.vision_tower.proj.weight'
        saved = state[vision_key].clone()
        with torch.no_grad():
            model.hf_model.get_vision_tower().vision_tower.proj.weight.add_(1)
        torch.testing.assert_close(state[vision_key], saved)
        model.load_trainable_state_dict(state)
        torch.testing.assert_close(model.hf_model.get_vision_tower().vision_tower.proj.weight, saved)
        old_state = {k: v for k, v in state.items() if 'vision_tower' not in k}
        with self.assertRaisesRegex(ValueError, 'must include CLIP'):
            model.load_trainable_state_dict(old_state)

    def test_sample_weighted_aggregation_includes_every_component(self):
        alg = make_algorithm()
        for state, value in zip(alg.client_adapters, (1., 5.)):
            for key in state:
                state[key] = torch.full_like(state[key], value, dtype=torch.bfloat16)
        alg.server_aggre()
        self.assertEqual(alg.client_weight, [.25, .75])
        for key, value in alg.server_adapter.items():
            self.assertEqual(value.dtype, torch.bfloat16)
            torch.testing.assert_close(value, torch.full_like(value, 4.))
            for state in alg.client_adapters:
                torch.testing.assert_close(state[key], value)
        alg._load_client_to_gpu(0, 0)
        with torch.no_grad():
            next(alg.gpu_models[0].parameters()).add_(10)
        alg._save_client_from_gpu(0, 0)
        # Local training must not mutate the broadcast state or another client.
        for key in alg.server_adapter:
            torch.testing.assert_close(alg.client_adapters[1][key], alg.server_adapter[key])
        metrics = alg.parameter_metrics()
        self.assertEqual(metrics['trainable_percentage'], 100.)
        self.assertEqual(metrics['private_params'], 0)
        self.assertEqual(alg.communication_download_bytes(0),
                         sum(v.numel() * 2 for v in alg.server_adapter.values()))

    def test_fedavg_rejects_missing_counts_and_missing_vision(self):
        alg = make_algorithm()
        alg.args.train_sample_counts = [0, 3]
        with self.assertRaises(ValueError):
            alg.server_aggre()
        alg.args.train_sample_counts = [1, 3]
        del alg.client_adapters[1]['model.vision_tower.vision_tower.proj.weight']
        with self.assertRaisesRegex(ValueError, 'parameter sets differ'):
            alg.server_aggre()

    def test_adamw_state_is_reset_between_clients_and_rounds(self):
        alg = make_algorithm()
        optimizer = alg.gpu_optimizers[0]
        self.assertIs(type(optimizer), torch.optim.AdamW)
        self.assertEqual(optimizer.defaults['betas'], (.9, .999))
        self.assertEqual(optimizer.defaults['eps'], 1e-8)
        self.assertEqual(optimizer.defaults['weight_decay'], 0.)
        for cid in (0, 1, 0):
            alg._load_client_to_gpu(cid, 0)
            self.assertEqual(len(optimizer.state), 0)
            next(alg.gpu_models[0].parameters()).sum().backward()
            optimizer.step()
            self.assertEqual(next(iter(optimizer.state.values()))['step'].item(), 1)
            alg._save_client_from_gpu(cid, 0)
            self.assertIsNone(alg.client_opt_states[cid])

    def test_cosine_warmup_continues_across_rounds_and_resume(self):
        alg = make_algorithm()
        alg.args.iters = 20
        alg.args.warmup_ratio = .1
        rates = []

        def training(model, loader, optimizer, device, scheduler, error_if_nonfinite):
            self.assertTrue(error_if_nonfinite)
            for _ in loader:
                rates.append(optimizer.param_groups[0]['lr'])
                optimizer.step()
                scheduler.step()
            return .1, 0.

        def run(algorithm, rnd):
            with patch.object(algorithm, '_start_memory_tracking', return_value=[0]), \
                    patch.object(algorithm, '_finish_memory_tracking'), \
                    patch.object(algorithm, '_record_download'), \
                    patch.object(algorithm, '_record_upload'), \
                    patch('alg.VLM.fedavg_vlm.train_vlm', side_effect=training):
                algorithm.client_train(0, [None, None], rnd)

        for rnd in (0, 1, 2):
            run(alg, rnd)
        expected = [0., .25, .5, .75, 1., .5 * (1 + math.cos(math.pi / 36))]
        for actual, scale in zip(rates, expected):
            self.assertAlmostEqual(actual, 2e-5 * scale)
        rates.clear()
        restored = make_algorithm()
        restored.args.iters, restored.args.warmup_ratio = 20, .1
        run(restored, 2)
        self.assertAlmostEqual(rates[0], 2e-5)
        self.assertEqual(_cosine_warmup_scale(40, 40, 4), 0.)

    def test_recipe_fingerprint_rejects_old_fullft_resume(self):
        args = make_algorithm().args
        self.assertEqual(args.lr, 2e-5)
        self.assertEqual(parse_args([]).lr, 2e-4)
        self.assertEqual(parse_args(['--alg', 'fedavg_vlm', '--lr', '0.001']).lr, .001)
        original = _fingerprint(args)
        changed = copy.copy(args)
        changed.iters += 1
        self.assertNotEqual(original, _fingerprint(changed))
        changed = copy.copy(args)
        changed.train_sample_counts = [2, 2]
        self.assertNotEqual(original, _fingerprint(changed))
        fake = FakeAlgorithm(args)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'full.pth')
            last = str(Path(tmp) / 'full_last.pth')
            save_vlm_checkpoint(fake, last, {'completed_round': 5})
            saved = torch.load(last, weights_only=False)
            self.assertEqual(saved['fullft_recipe'], fullft_config(args))
            self.assertEqual(load_vlm_resume(fake, path)['start_iter'], 5)
            saved['experiment_fingerprint'] = 'old frozen-CLIP fingerprint'
            torch.save(saved, last)
            with self.assertRaisesRegex(ValueError, 'incompatible VLM'):
                load_vlm_resume(fake, path)

    def test_nonfinite_loss_aborts_instead_of_aggregating_stale_client(self):
        model = SimpleNamespace(hf_model=nn.Linear(1, 1),
                                forward_loss=lambda *args: torch.tensor(float('inf')))
        optimizer = torch.optim.AdamW(model.hf_model.parameters())
        with self.assertRaises(FloatingPointError):
            train_vlm(model, [(None, None, None)], optimizer, 'cpu', error_if_nonfinite=True)


if __name__ == '__main__':
    unittest.main()
