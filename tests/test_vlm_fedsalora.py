"""CPU FedSA-LoRA-LLaVA protocol, optimizer and checkpoint regressions."""
import copy
import importlib.util
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from alg.fedsalora_vlm import fedsalora_vlm, fedsa_config
from tests.test_vlm_fedavglora import llava_med, DummyHFModel, ROOT
from util.evalandprint_vlm import save_vlm_checkpoint, load_vlm_resume, _last_ckpt
from util.train_vlm import train_vlm


def cli_args(argv):
    from alg.algs_vlm import VLM_ALGORITHMS
    registry = types.ModuleType('alg.algs_vlm')
    registry.get_vlm_algorithm = object
    registry.VLM_ALGORITHMS = VLM_ALGORITHMS
    spec = importlib.util.spec_from_file_location('_test_main_vlm_fedsa', ROOT / 'main_vlm.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'alg.algs_vlm': registry}):
        spec.loader.exec_module(module)
    return module.parse_args(argv)


class TinySA(nn.Module):
    def __init__(self):
        super().__init__()
        self.hf_model = nn.Module()
        self.hf_model.mm_projector = nn.Linear(2, 2)
        self.hf_model.projection = llava_med._LoRALinear(nn.Linear(2, 1), 8, 16., dropout=.05)

    def forward_loss(self, images, questions, answers, device):
        prediction = self.hf_model.projection(self.hf_model.mm_projector(images))
        return (prediction - answers).square().mean()

    def trainable_state_dict(self):
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state):
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if params.keys() != state.keys():
            raise ValueError('Incorrect trainable state')
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(state[k])

    def count_trainable_params(self):
        return (sum(p.numel() for p in self.parameters() if p.requires_grad),
                sum(p.numel() for p in self.parameters()))


def make_algorithm():
    alg = fedsalora_vlm.__new__(fedsalora_vlm)
    nn.Module.__init__(alg)
    alg.args = SimpleNamespace(
        alg='fedsalora_vlm', n_clients=2, train_sample_counts=[1, 3],
        lr=.005, weight_decay=0., lora_r=8, lora_alpha=16.,
        lora_dropout=.05, local_epochs=1, iters=200)
    alg.n_gpus = 1
    alg.gpu_models = {0: TinySA()}
    alg.gpu_optimizers = {0: alg._make_optimizer(
        [p for p in alg.gpu_models[0].parameters() if p.requires_grad])}
    alg.server_adapter = alg.gpu_models[0].trainable_state_dict()
    alg.client_adapters = [copy.deepcopy(alg.server_adapter) for _ in range(2)]
    alg.client_opt_states = [None, None]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete = True
    alg._global_eval_ready = False
    alg.early_stop_ref = .5
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    return alg


class FedSAVLMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        # Nontrivial gradients expose accidental grad clipping or Adam updates.
        self.loaders = [[(torch.tensor([[2., 4.], [7., -8.]]), [],
                          torch.tensor([[8.], [-5.]]))]] * 2

    def test_seven_targets_frozen_base_and_official_scaling_dropout(self):
        wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
        nn.Module.__init__(wrapper)
        wrapper.hf_model = DummyHFModel()
        wrapper.mode = 'fedsalora'
        wrapper._apply_mode('fedsalora', 8, 16.)
        for layer in wrapper.hf_model.model.layers:
            projections = [getattr(layer.self_attn, name) for name in
                           ('q_proj', 'k_proj', 'v_proj', 'o_proj')]
            projections += [getattr(layer.mlp, name) for name in
                            ('gate_proj', 'up_proj', 'down_proj')]
            for m in projections:
                self.assertIsInstance(m, llava_med._LoRALinear)
                self.assertEqual(m.scale, 2.)
                self.assertEqual(m.lora_dropout.p, .05)
                self.assertTrue(m.lora_A.requires_grad and m.lora_B.requires_grad)
                self.assertFalse(m.linear.weight.requires_grad)
                self.assertEqual(torch.count_nonzero(m.lora_B).item(), 0)
        for name, p in wrapper.hf_model.named_parameters():
            self.assertEqual(p.requires_grad,
                             any(tag in name for tag in ('lora_A', 'lora_B', 'mm_projector')))
        state = wrapper.trainable_state_dict()
        state.pop(next(k for k in state if 'lora_B' in k))
        with self.assertRaisesRegex(ValueError, 'must include'):
            wrapper.load_trainable_state_dict(state)

    def test_source_llm_cli_defaults_and_launcher(self):
        args = cli_args(['--alg', 'fedsalora_vlm'])
        self.assertEqual((args.lr, args.lora_r, args.lora_alpha, args.lora_dropout),
                         (.005, 8, 16., .05))
        self.assertEqual((args.weight_decay, args.warmup_ratio), (0., 0.))
        self.assertEqual((args.batch, args.local_epochs, args.iters), (16, 1, 200))
        self.assertIn('/llm/', fedsa_config(args)['source_config'])
        launcher = (ROOT / 'run_vlm_benchmark.sh').read_text().split('        fedsalora_vlm)')[1].split(';;')[0]
        self.assertIn('LR=0.005', launcher)
        self.assertIn('--lora_dropout 0.05', launcher)

    def test_weighted_a_projector_arithmetic_b_and_private_b_preservation(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            for key, tensor in state.items():
                tensor.fill_((2., 6.)[cid] if 'lora_B' in key else (1., 3.)[cid])
        original_b = [copy.deepcopy(s) for s in alg.client_adapters]
        alg.server_aggre()
        self.assertFalse(alg._global_eval_ready)
        for key, value in alg.server_adapter.items():
            if 'lora_B' not in key:
                torch.testing.assert_close(value, torch.full_like(value, 2.5))
        self.assertEqual(alg._upload_bytes, 0)
        alg.prepare_global_evaluation()
        b_bytes = sum(alg._state_bytes({k: v for k, v in s.items() if 'lora_B' in k})
                      for s in alg.client_adapters)
        self.assertEqual(alg._upload_bytes, b_bytes)
        self.assertEqual(alg._evaluation_upload_bytes, b_bytes)
        for key, value in alg.server_adapter.items():
            if 'lora_B' in key:
                torch.testing.assert_close(value, torch.full_like(value, 4.))
                for cid in range(2):
                    torch.testing.assert_close(alg.client_adapters[cid][key], original_b[cid][key])
        shared_bytes = alg._state_bytes({k: v for k, v in alg.server_adapter.items() if 'lora_B' not in k})
        self.assertEqual(alg.communication_upload_bytes(0), shared_bytes)
        self.assertEqual(alg.communication_download_bytes(0), shared_bytes)
        # Adding a target-domain state cannot silently influence B averaging.
        alg.client_adapters.append(copy.deepcopy(alg.client_adapters[0]))
        with self.assertRaisesRegex(ValueError, 'visible training clients'):
            alg.prepare_global_evaluation()

    def test_server_eval_refreshes_b_once_and_p_keeps_local_b(self):
        alg = make_algorithm()
        key = next(k for k in alg.server_adapter if 'lora_B' in k)
        alg.client_adapters[0][key].fill_(2.)
        alg.client_adapters[1][key].fill_(6.)
        alg.server_aggre()
        def evaluate(model, loader, device, max_samples=None):
            return 0., model.trainable_state_dict()[key].float().mean().item()
        with patch('alg.base_vlm.eval_vlm', side_effect=evaluate):
            self.assertEqual(alg.server_eval('G')[1], 4.)
            upload = alg._upload_bytes
            self.assertEqual(alg.server_eval('U')[1], 4.)
            self.assertEqual(alg.client_eval(0, 'P')[1], 2.)
            self.assertEqual(alg.client_eval(1, 'P')[1], 6.)
            self.assertEqual(alg._upload_bytes, upload)
            state = copy.deepcopy(alg.client_adapters[1])
            state[key].fill_(10.)
            alg.load_client_adapter(1, state)
            self.assertEqual(alg.server_eval('G')[1], 6.)
            self.assertEqual(alg._upload_bytes, 2 * upload)

    def test_client_training_matches_fresh_unclipped_sgd(self):
        alg = make_algorithm()
        for round_idx in range(2):
            for cid in range(2):
                ref = copy.deepcopy(alg.gpu_models[0])
                ref.load_trainable_state_dict(alg.client_adapters[cid])
                opt = torch.optim.SGD([p for p in ref.parameters() if p.requires_grad], lr=.005)
                torch.manual_seed(23 + cid)
                train_vlm(ref, self.loaders[cid], opt, 'cpu', max_grad_norm=float('inf'))
                previous_optimizer = alg.gpu_optimizers[0]
                torch.manual_seed(23 + cid)
                alg.client_train(cid, self.loaders[cid], round_idx)
                self.assertIsNot(alg.gpu_optimizers[0], previous_optimizer)
                self.assertIsInstance(alg.gpu_optimizers[0], torch.optim.SGD)
                # Some PyTorch versions retain a {'momentum_buffer': None}
                # placeholder even for momentum=0; it carries no history.
                self.assertTrue(all(s.get('momentum_buffer') is None
                                    for s in alg.gpu_optimizers[0].state.values()))
                self.assertIsNone(alg.client_opt_states[cid])
                for k, value in ref.trainable_state_dict().items():
                    torch.testing.assert_close(value, alg.client_adapters[cid][k], rtol=0, atol=0)
            alg.server_aggre()

    def test_resume_restores_private_b_eval_state_rng_and_next_round(self):
        alg = make_algorithm()
        for cid in range(2):
            alg.client_train(cid, self.loaders[cid], 0)
        alg.server_aggre()
        alg.prepare_global_evaluation()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'fedsa.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            random_expected = torch.rand(4)
            for cid in range(2):
                alg.client_train(cid, self.loaders[cid], 1)
            alg.server_aggre()
            alg.prepare_global_evaluation()
            restored = make_algorithm()
            # Foundation weights come from the same pretrained checkpoint in production.
            restored.gpu_models[0].load_state_dict(alg.gpu_models[0].state_dict())
            state = load_vlm_resume(restored, path)
            self.assertEqual(state['start_iter'], 1)
            self.assertTrue(restored._global_eval_ready)
            torch.testing.assert_close(torch.rand(4), random_expected, rtol=0, atol=0)
            for cid in range(2):
                restored.client_train(cid, self.loaders[cid], 1)
            restored.server_aggre()
            restored.prepare_global_evaluation()
            for expected, actual in zip(alg.client_adapters + [alg.server_adapter],
                                        restored.client_adapters + [restored.server_adapter]):
                for k in expected:
                    torch.testing.assert_close(expected[k], actual[k], rtol=0, atol=0)
            self.assertEqual(alg.efficiency_state_dict(), restored.efficiency_state_dict())
            ckpt = torch.load(_last_ckpt(path), weights_only=False)
            ckpt['experiment_fingerprint'] = 'old_qv_adam_recipe'
            torch.save(ckpt, _last_ckpt(path))
            with self.assertRaisesRegex(ValueError, 'incompatible VLM resume'):
                load_vlm_resume(restored, path)

    def test_invalid_client_counts_and_shapes_fail_before_aggregation(self):
        alg = make_algorithm()
        alg.args.train_sample_counts = [1, 0]
        with self.assertRaisesRegex(ValueError, 'positive training counts'):
            alg.server_aggre()
        alg.args.train_sample_counts = [1, 3]
        key = next(iter(alg.server_adapter))
        alg.client_adapters[1][key] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            alg.server_aggre()


if __name__ == '__main__':
    unittest.main()
