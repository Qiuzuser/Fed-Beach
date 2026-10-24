"""PEGO-LLaVA math, group identity, FP32 Adam history and resumable training."""
import ast
import copy
import csv
import importlib.util
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from alg.VLM.fedpego_vlm import fedpego_vlm, pego_config
from network.VLM.pego_vlm import MistralPEGOLinear, _TiledProductL1, pego_vlm_penalties
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.vlm.evaluation import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_resume


class TinyPEGO(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.hf_model = nn.Module()
        self.hf_model.mm_projector = nn.Linear(3, 3)
        self.hf_model.projection = MistralPEGOLinear(nn.Linear(3, 2), r=4, groups=4)
        self.to(dtype=dtype)

    def forward_loss(self, images, questions, answers, device):
        pred = self.hf_model.projection(self.hf_model.mm_projector(images))
        return nn.functional.cross_entropy(pred.float(), answers)

    def trainable_state_dict(self):
        return {k: p.detach().clone() for k, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state):
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if params.keys() != state.keys():
            raise ValueError('Incorrect grouped trainable state')
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(state[k])

    def count_trainable_params(self):
        return (sum(p.numel() for p in self.parameters() if p.requires_grad),
                sum(p.numel() for p in self.parameters()))


def make_algorithm(dtype=torch.float32):
    alg = fedpego_vlm.__new__(fedpego_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'fedpego_vlm', '--pego_chunk_rows', '1'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyPEGO(dtype)}
    opt = alg._make_optimizer([p for p in alg.gpu_models[0].parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None, None]
    alg.server_adapter = alg.gpu_models[0].trainable_state_dict()
    alg.client_adapters = [copy.deepcopy(alg.server_adapter) for _ in range(2)]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete = True
    alg.early_stop_ref = .5
    alg.last_train_components = {}
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    return alg


class PEGOMathTests(unittest.TestCase):
    def test_sum_of_groups_and_rank16_budget(self):
        torch.manual_seed(4)
        base = nn.Linear(5, 7)
        grouped = MistralPEGOLinear(copy.deepcopy(base), r=4, groups=4)
        ordinary = llava_med._LoRALinear(copy.deepcopy(base), r=16, alpha=1)
        count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
        self.assertEqual(count(grouped), count(ordinary))
        self.assertFalse(torch.equal(grouped.adapter.lora_A[0], grouped.adapter.lora_A[1]))
        x = torch.randn(2, 3, 5)
        torch.testing.assert_close(grouped(x), base(x), atol=0, rtol=0)
        with torch.no_grad():
            for b in grouped.adapter.lora_B:
                b.normal_()
        delta = sum(b @ a for a, b in zip(grouped.adapter.lora_A, grouped.adapter.lora_B))
        torch.testing.assert_close(grouped(x), nn.functional.linear(x, base.weight + delta, base.bias))

    def test_tiled_l1_backward_passes_double_precision_gradcheck(self):
        torch.manual_seed(25)
        a = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        b = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x, y: _TiledProductL1.apply(x, y, 2), (a, b)))
        z = torch.zeros_like(a, requires_grad=True)
        grad = torch.autograd.grad(_TiledProductL1.apply(z, b, 2), (z, b))
        self.assertTrue(all(torch.count_nonzero(g).item() == 0 for g in grad))

    def test_rectangular_gqa_and_ffn_penalties_match_dense_values_and_gradients(self):
        torch.manual_seed(18)
        for n_in, n_out in ((7, 3), (3, 11), (11, 3)):
            m = MistralPEGOLinear(nn.Linear(n_in, n_out), 4, 4)
            with torch.no_grad():
                for b in m.adapter.lora_B:
                    b.normal_()
            d = [b @ a for a, b in zip(m.adapter.lora_A, m.adapter.lora_B)]
            p_ref = sum((m.linear.weight @ g.T).abs().sum() for g in d)
            d_ref = sum((d[i] @ d[j].T).abs().sum() for i in range(4) for j in range(i + 1, 4))
            params = [p for p in m.parameters() if p.requires_grad]
            expected_grad = torch.autograd.grad(p_ref + d_ref, params)
            for chunk in (1, 2, 256):
                p, div = m.penalties(chunk)
                torch.testing.assert_close(p, p_ref)
                torch.testing.assert_close(div, d_ref)
                actual_grad = torch.autograd.grad(p + div, params)
                for actual, expected in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
            self.assertIsNone(m.linear.weight.grad)

    def test_against_executed_official_regularization_loop(self):
        source = Path('/data/zlh/code/CLIP/PEGO/domainbed/algorithms/algorithms.py')
        if not source.is_file():
            self.skipTest('optional official PEGO checkout unavailable')
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PEGO')
        update = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'update')
        loop = next(n for n in update.body if isinstance(n, ast.For))
        q, v = [MistralPEGOLinear(nn.Linear(4, 4), 4, 4) for _ in range(2)]
        for m in (q, v):
            with torch.no_grad():
                for b in m.adapter.lora_B:
                    b.normal_()
        ns = SimpleNamespace
        qkv = ns(qkv=ns(in_features=4, weight=torch.cat([
            q.linear.weight, torch.zeros_like(q.linear.weight), v.linear.weight])),
            linear_a_q=[ns(weight=a) for a in q.adapter.lora_A],
            linear_b_q=[ns(weight=b) for b in q.adapter.lora_B],
            linear_a_v=[ns(weight=a) for a in v.adapter.lora_A],
            linear_b_v=[ns(weight=b) for b in v.adapter.lora_B])
        official_self = ns(lora_nums=4, featurizer=ns(network=ns(lora_vit=ns(
            transformer=ns(resblocks=[ns(attn=ns(qkv=qkv))])))))
        env = {'self': official_self, 'torch': torch, 'loss_o': 0}
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(source), 'exec'), env)
        expected = env['loss_o']
        actual = sum(sum(m.penalties(2)) for m in (q, v))
        torch.testing.assert_close(actual, expected)
        parameters = [p for m in (q, v) for p in m.parameters() if p.requires_grad]
        for a, b in zip(torch.autograd.grad(actual, parameters), torch.autograd.grad(expected, parameters)):
            torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)

    def test_every_layer_projection_group_has_gradient_and_base_is_frozen(self):
        wrapper = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
        nn.Module.__init__(wrapper)
        wrapper.hf_model = DummyHFModel()
        wrapper.mode = 'pego'
        wrapper._apply_mode('pego', 4, 4.)
        projections = [m for m in wrapper.modules() if isinstance(m, MistralPEGOLinear)]
        self.assertEqual(len(projections), 14)
        for m in projections:
            with torch.no_grad():
                for b in m.adapter.lora_B:
                    b.normal_()
        sum(pego_vlm_penalties(wrapper, 2)).backward()
        for n, p in wrapper.hf_model.named_parameters():
            self.assertEqual(p.requires_grad, any(tag in n for tag in ('lora_A', 'lora_B', 'mm_projector')))
            if 'lora_' in n:
                self.assertTrue(torch.isfinite(p.grad).all(), n)
                self.assertGreater(p.grad.abs().sum().item(), 0, n)
            else:
                self.assertIsNone(p.grad, n)  # Projector is trained by task loss, not PEGO penalty.
        state = wrapper.trainable_state_dict()
        state.pop(next(k for k in state if 'lora_B' in k))
        with self.assertRaisesRegex(ValueError, 'must include'):
            wrapper.load_trainable_state_dict(state)


class PEGOFederationTests(unittest.TestCase):
    def test_distinct_group_factors_aggregate_separately_and_communication_counts_all(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            for index, value in enumerate(state.values()):
                value.fill_(index + 100 * cid)
        alg.server_aggre()
        for index, (name, value) in enumerate(alg.server_adapter.items()):
            torch.testing.assert_close(value, torch.full_like(value, index + 75))
            for state in alg.client_adapters:
                torch.testing.assert_close(state[name], value)
        self.assertEqual(sum('lora_' in k for k in alg.server_adapter), 8)
        size = sum(v.numel() * v.element_size() for v in alg.server_adapter.values())
        for cid in range(2):
            self.assertEqual(alg.communication_upload_bytes(cid), size)
            self.assertEqual(alg.communication_download_bytes(cid), size)

    def test_bf16_fp32_adam_states_resume_and_loss_components(self):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(8)
            alg = make_algorithm(dtype)
            batch = (torch.randn(2, 3, dtype=dtype), [], torch.tensor([0, 1]))
            loader = [batch, batch]
            frozen = alg.gpu_models[0].hf_model.projection.linear.weight.detach().clone()
            for cid in range(2):
                alg.client_train(cid, loader, 0)
                state = alg.client_opt_states[cid]
                for history in state['state'].values():
                    self.assertEqual(history['exp_avg'].dtype, torch.float32)
                    self.assertEqual(history['exp_avg_sq'].dtype, torch.float32)
                    self.assertEqual(int(history['step']), 2)
                values = alg.last_train_components[cid]
                self.assertAlmostEqual(values['total_loss'], values['task_loss'] +
                                       .001 * (values['preserve_loss'] + values['diversify_loss']), places=5)
            torch.testing.assert_close(alg.gpu_models[0].hf_model.projection.linear.weight, frozen, rtol=0, atol=0)
            alg.server_aggre()
            self.assertTrue(all(v.dtype == dtype for v in alg.server_adapter.values()))
            self.assertIsInstance(alg.gpu_optimizers[0], torch.optim.Adam)
            with tempfile.TemporaryDirectory() as tmp:
                path = str(Path(tmp) / 'pego.pth')
                save_vlm_checkpoint(alg, _last_ckpt(path), {
                    'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
                for cid in range(2):
                    alg.client_train(cid, loader, 1)
                alg.server_aggre()
                restored = make_algorithm(dtype)
                restored.gpu_models[0].load_state_dict(alg.gpu_models[0].state_dict())
                self.assertEqual(load_vlm_resume(restored, path)['start_iter'], 1)
                for cid in range(2):
                    restored.client_train(cid, loader, 1)
                restored.server_aggre()
                for name, value in alg.server_adapter.items():
                    torch.testing.assert_close(value, restored.server_adapter[name], rtol=0, atol=0)
                for expected, actual in zip(alg.client_opt_states, restored.client_opt_states):
                    for key, state in expected['state'].items():
                        for name, value in state.items():
                            torch.testing.assert_close(actual['state'][key][name], value, rtol=0, atol=0)
                self.assertEqual(alg.efficiency_state_dict(), restored.efficiency_state_dict())
                restored.args.pego_groups = 2
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    load_vlm_resume(restored, path)

    def test_recipe_fingerprint_and_rank16_control(self):
        args = cli_args(['--alg', 'fedpego_vlm'])
        self.assertEqual((args.pego_groups, args.lora_r, args.lora_alpha, args.lora_dropout), (4, 4, 4., 0.))
        self.assertEqual((args.lr, args.weight_decay, args.pego_lambda), (5e-4, 0., .001))
        self.assertEqual((args.batch, args.local_epochs, args.iters), (16, 1, 200))
        self.assertEqual(cli_args(['--alg', 'fedavglora_vlm']).lora_r, 16)
        before = _fingerprint(args)
        args.pego_lambda = .002
        self.assertNotEqual(_fingerprint(args), before)
        self.assertEqual(pego_config(args)['effective_rank_budget'], 16)

    def test_component_csv_and_plot(self):
        # Isolate plotting from unrelated GPU-only algorithm imports.
        from alg.VLM.algs_vlm import VLM_ALGORITHMS
        spec = importlib.util.spec_from_file_location(
            '_pego_logging_test', Path(__file__).resolve().parents[1] / 'util/vlm/legacy.py')
        main = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'alg.VLM.algs_vlm': SimpleNamespace(
                get_vlm_algorithm=object, VLM_ALGORITHMS=VLM_ALGORITHMS)}):
            spec.loader.exec_module(main)
        values = dict(task_loss=1., preserve_loss=2., diversify_loss=3.,
                      weighted_regularization=.005, total_loss=1.005)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'pego.pth')
            main._log_pego_components(path, 0, {0: values, 1: values})
            main._plot_pego_components(path)
            with open(path.replace('.pth', '_loss_components.csv')) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['round'], '1')
            self.assertEqual(float(rows[0]['weighted_regularization']), .005)
            self.assertTrue(Path(path.replace('.pth', '_loss_components.png')).is_file())


if __name__ == '__main__':
    unittest.main()
