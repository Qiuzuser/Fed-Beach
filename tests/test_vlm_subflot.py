"""Structured SubFLOT: source SAR, compact OT, exact budgets, G/P and resume."""
import copy
import itertools
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from alg.subflot_vlm import subflot_vlm, PerturbedGradientDescent, train_subflot, subflot_config
from network.subflot_vlm import (
    unit_name, unit_names, is_projector, select_units, training_mode, candidate_state,
    load_state, compact_descriptor, ot_discrepancy, budget_selection,
)
from tests.test_vlm_fedavglora import llava_med
from tests.test_vlm_fedsalora import cli_args
from tests.test_vlm_selective_layer import Loader
from util.evalandprint_vlm import save_vlm_checkpoint, load_vlm_resume, load_vlm_checkpoint, _last_ckpt, _fingerprint


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)
        self.k_proj, self.v_proj = nn.Linear(8, 4, bias=False), nn.Linear(8, 4, bias=False)

    def forward(self, x):
        return self.o_proj(torch.tanh(self.q_proj(x) + self.k_proj(x).repeat_interleave(2, -1))
                           * self.v_proj(x).repeat_interleave(2, -1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(8, 16, bias=False), nn.Linear(8, 16, bias=False)
        self.down_proj = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp = Attention(), MLP()
        self.input_layernorm, self.post_attention_layernorm = nn.LayerNorm(8), nn.LayerNorm(8)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TinySubFLOT(llava_med.LLaVAMedModel):
    def __init__(self, dtype=torch.float32):
        nn.Module.__init__(self)
        self.mode = 'subflot'
        self.hf_model = nn.Module()
        self.hf_model.model = nn.Module()
        base = self.hf_model.model
        base.layers = nn.ModuleList([Block() for _ in range(4)])
        base.mm_projector = nn.Linear(8, 8)
        base.vision_tower = nn.Linear(8, 8)
        base.embed_tokens, base.norm = nn.Embedding(7, 8), nn.LayerNorm(8)
        self.hf_model.lm_head = nn.Linear(8, 7, bias=False)
        self.hf_model.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
        self.hf_model.to(dtype)
        select_units(self, [])

    def forward_loss(self, images, questions, answers, device):
        base = self.hf_model.model
        x = base.mm_projector(base.vision_tower(images))
        for layer in base.layers:
            x = layer(x)
        return F.cross_entropy(self.hf_model.lm_head(base.norm(x)).float(), answers)


def make_algorithm(dtype=torch.float32, **options):
    alg = subflot_vlm.__new__(subflot_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'subflot_vlm', '--subflot_budget_ratio', '.25', '--subflot_mlp_groups', '4'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [4, 6]
    for k, v in options.items():
        setattr(alg.args, k, v)
    alg.n_gpus, alg.gpu_models = 1, {0: TinySubFLOT(dtype)}
    optimizer = alg._make_optimizer([p for p in alg.gpu_models[0].parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: optimizer}
    alg.client_opt_states = [copy.deepcopy(optimizer.state_dict()) for _ in range(2)]
    alg.gpu_locks, alg._efficiency_lock = {0: threading.Lock()}, threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes, alg._efficiency_complete = [0, 0], True
    alg.early_stop_ref = None
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    alg._init_subflot()
    return alg


def loaders(dtype=torch.float32):
    batch = (torch.randn(2, 8).to(dtype), ['q1', 'q2'], torch.tensor([1, 6]))
    return [Loader([batch, batch]), Loader([batch, batch, batch])]


def run_round(alg, data, index):
    alg.prepare_round(index, data)
    for cid, loader in enumerate(data):
        alg.client_train(cid, loader, index)
    alg.server_aggre()


class SubFLOTTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(14)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_scope_and_gqa_group_descriptors(self):
        m = TinySubFLOT()
        units = unit_names(m)
        names = set(dict(m.hf_model.named_parameters()))
        training_mode(m, [units[0], units[3]])
        active = {n for n, p in m.hf_model.named_parameters() if p.requires_grad}
        self.assertEqual(active, {n for n in names if unit_name(n) in (units[0], units[3]) or is_projector(n)})
        self.assertTrue(all('layernorm' not in n for n in active))
        self.assertFalse(m.hf_model.model.vision_tower.training)
        self.assertFalse(m.hf_model.model.layers[1].self_attn.training)
        self.assertTrue(m.hf_model.model.layers[1].mlp.training)
        self.assertEqual(set(dict(m.hf_model.named_parameters())), names)
        state = candidate_state(m)
        attention = compact_descriptor(state, units[0], 4, 2, 4)
        self.assertEqual(tuple(attention.shape), (4, 4))
        for h in range(4):
            q = state[units[0] + '.q_proj.weight'][h*2:h*2+2].norm()
            k = state[units[0] + '.k_proj.weight'][(h//2)*2:(h//2)*2+2].norm()
            torch.testing.assert_close(attention[h, :2], torch.stack((q, k)).double())
        ffn = compact_descriptor(state, units[1], 4, 2, 4)
        self.assertEqual(tuple(ffn.shape), (4, 3))
        self.assertAlmostEqual(ffn[1, 2].item(), state[units[1] + '.down_proj.weight'][:, 4:8].norm().item())

    def test_exact_uniform_emd_matches_all_permutations_and_handles_zero_cost(self):
        x, y = torch.rand(4, 3, dtype=torch.float64), torch.rand(4, 3, dtype=torch.float64)
        xn, yn = x / (x.norm(dim=1, keepdim=True) + 1e-9), y / (y.norm(dim=1, keepdim=True) + 1e-9)
        cost = torch.cdist(xn, yn).square()
        cost /= cost.sum()
        expected = min(sum(cost[i, p[i]].item() for i in range(4)) / 4 for p in itertools.permutations(range(4)))
        self.assertAlmostEqual(ot_discrepancy(x, y), expected, places=14)
        self.assertEqual(ot_discrepancy(x, x[[2, 0, 3, 1]]), 0.)
        self.assertEqual(ot_discrepancy(torch.zeros(3, 4), torch.zeros(3, 4)), 0.)
        with self.assertRaises(ValueError):
            ot_discrepancy(x, y[:3])

    def test_parameter_knapsack_matches_bruteforce_and_not_top_module_count(self):
        costs = [2, 9, 2, 9, 2, 9]
        scores = [4., 10., 4., 3., 4., 2.]
        chosen = budget_selection(scores, costs, 9)
        self.assertEqual(chosen, [0, 2, 4])  # 3 small modules beat one large module.
        rng = np.random.default_rng(3)
        for _ in range(20):
            values, budget = rng.random(6), int(rng.integers(2, 30))
            chosen = budget_selection(values, costs, budget)
            possible = [sum(values[i] for i in range(6) if flags[i])
                        for flags in itertools.product((0, 1), repeat=6)
                        if sum(costs[i] for i in range(6) if flags[i]) <= budget]
            self.assertAlmostEqual(sum(values[chosen]), max(possible), places=13)
            self.assertLessEqual(sum(costs[i] for i in chosen), budget)
        self.assertEqual(sum(costs[i] for i in budget_selection([0.] * 6, costs, 9)), 9)

    def test_source_sar_update_and_half_squared_loss_not_weight_decay(self):
        p = nn.Parameter(torch.tensor([1., -2.]))
        anchor = torch.tensor([.5, -1.])
        optimizer = PerturbedGradientDescent([p], lr=.01, mu=.4)
        p.grad = torch.tensor([.2, .1])
        expected = p.detach() - .01 * (p.grad + .4 * (p.detach() - anchor))
        optimizer.step([anchor])
        torch.testing.assert_close(p, expected, rtol=0, atol=0)
        self.assertEqual(optimizer.state_dict()['state'], {})
        m = TinySubFLOT()
        chosen = unit_names(m)[:2]
        reference = copy.deepcopy(m)
        training_mode(reference, chosen)
        params = [p for p in reference.parameters() if p.requires_grad]
        initial = [p.detach().clone() for p in params]
        expected_totals = np.zeros(3)
        data = loaders()[1]
        for x, q, a in data:
            reference.zero_grad(set_to_none=True)
            ce = reference.forward_loss(x, q, a, 'cpu')
            penalty = .5 * .3 * sum((p - v).square().sum() for p, v in zip(params, initial))
            (ce + penalty).backward()
            with torch.no_grad():
                for p in params:
                    p.add_(p.grad, alpha=-.01)
            expected_totals += [ce.item(), penalty.item(), (ce + penalty).item()]
        select_units(m, chosen)
        result = train_subflot(m, data, chosen, PerturbedGradientDescent(
            [p for p in m.parameters() if p.requires_grad], lr=.01, mu=.3))
        for key, p in m.state_dict().items():
            torch.testing.assert_close(p, reference.state_dict()[key], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose([result[k] for k in ('task_loss', 'sar_loss', 'total_loss')], expected_totals/3, rtol=1e-6)
        self.assertGreater(result['sar_loss'], 0)

    def test_history_otp_anchor_uses_previous_global_fallback_and_no_target_data(self):
        alg = make_algorithm()
        old_global = copy.deepcopy(alg.server_adapter)
        old_descriptors = copy.deepcopy(alg.global_descriptors)
        old_unit, new_unit = alg.units[0], alg.units[1]
        # Both units change globally, but only old_unit has client history.
        for k in alg._keys([old_unit, new_unit], projector=False):
            alg.server_adapter[k] = old_global[k] + 2
        alg.global_descriptors = alg._descriptors(alg.server_adapter)
        alg.history_states = [{k: old_global[k] - 4 for k in alg.unit_keys[old_unit]}, {}]
        with patch('alg.subflot_vlm.budget_selection', return_value=[0, 1]):
            alg._dispatch(old_global, old_descriptors)
        for cid in (0, 1):
            for key in alg._keys([old_unit, new_unit], projector=False):
                history = alg.history_states[cid].get(key, old_global[key])
                torch.testing.assert_close(alg.client_adapters[cid][key], .5 * alg.server_adapter[key] + .5 * history)
        self.assertNotEqual(alg.selection_scores[0][0], alg.selection_scores[1][0])
        class Unreadable(Loader):
            def __iter__(self):
                raise AssertionError('OTP must not read any training examples')
        alg.prepare_round(0, [Unreadable(list(x)) for x in loaders()])
        with self.assertRaises(RuntimeError):
            alg.server_eval([])

    def test_overlap_aggregation_broadcast_personalization_and_exact_bytes(self):
        alg = make_algorithm(torch.bfloat16, subflot_budget_ratio=.5)
        initial = copy.deepcopy(alg.server_adapter)
        a, b, c = alg.units[:3]
        alg.selected = [[a, b], [b, c]]
        alg.prepared_round, alg.client_round = 0, [0, 0]
        alg.last_payload = [dict(upload=0, download=0) for _ in range(2)]
        before = alg._download_bytes
        for cid in (0, 1):
            alg.client_adapters[cid] = {k: torch.full_like(initial[k], 2 + cid * 5) for k in alg._keys(alg.selected[cid])}
        with patch('alg.subflot_vlm.budget_selection', side_effect=[[0, 1], [1, 2]]):
            alg.server_aggre()
        for key, p in alg.server_adapter.items():
            u = unit_name(key)
            if u not in (a, b, c) and not is_projector(key):
                torch.testing.assert_close(p, initial[key], rtol=0, atol=0)
            else:
                val = 2 if u == a else 7 if u == c else 5  # training counts 4:6
                torch.testing.assert_close(p, torch.full_like(p, val), rtol=0, atol=0)
        shared_key = alg.unit_keys[b][0]
        self.assertEqual(alg.client_adapters[0][shared_key].flatten()[0], 3.5)
        self.assertEqual(alg.client_adapters[1][shared_key].flatten()[0], 6.)
        union = sum(initial[k].numel() * 2 for k in alg._keys([a, b, c]))
        personalized = sum(sum(initial[k].numel()*2 for k in alg._keys(s, projector=False)) + len(s)*8 for s in alg.selected)
        self.assertEqual(alg._download_bytes - before, 2 * union + personalized)
        def evaluate(model, *a, **kw):
            return 0., dict(model.hf_model.named_parameters())[shared_key].flatten()[0].item()
        with patch('alg.subflot_vlm.eval_vlm', side_effect=evaluate):
            self.assertEqual(alg.server_eval([])[1], 5.)
            self.assertEqual(alg.client_eval(0, [])[1], 3.5)
            self.assertEqual(alg.client_eval(1, [])[1], 6.)
            self.assertEqual(alg.server_eval([])[1], 5.)

    def test_fp32_bf16_resume_exact_training_selection_and_counters(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                alg, data = make_algorithm(dtype, subflot_lr_decay=.99), loaders(dtype)
                for cid, selected in enumerate(alg.selected):
                    self.assertLessEqual(sum(alg.costs[alg.units.index(u)] for u in selected), alg.budgets[cid])
                run_round(alg, data, 0)
                rng = torch.get_rng_state().clone()
                with tempfile.TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / 'subflot.pth')
                    save_vlm_checkpoint(alg, path)
                    save_vlm_checkpoint(alg, _last_ckpt(path), dict(completed_round=1, efficiency=alg.efficiency_state_dict()))
                    run_round(alg, data, 1)
                    resumed = make_algorithm(dtype, subflot_lr_decay=.99)
                    # Same frozen pretrained model, as in a real restart.
                    resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
                    self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
                    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                    run_round(resumed, data, 1)
                    self.assertEqual(alg.selected, resumed.selected)
                    self.assertEqual(alg.selection_scores, resumed.selection_scores)
                    self.assertEqual(alg.efficiency_state_dict(), resumed.efficiency_state_dict())
                    for left, right in [(alg.server_adapter, resumed.server_adapter), *zip(alg.client_adapters, resumed.client_adapters)]:
                        for k in left:
                            torch.testing.assert_close(left[k], right[k], rtol=0, atol=0)
                    self.assertAlmostEqual(alg.train_stats[0]['lr'], .0099)
                    bad = alg.training_state_dict()
                    bad['selected'][0] = ['model.layers.999.mlp']
                    with self.assertRaises(ValueError):
                        alg.validate_training_state(bad)
                    load_vlm_checkpoint(resumed, path)
                    resumed.args.subflot_mu = .7
                    with self.assertRaises(ValueError):
                        load_vlm_resume(resumed, path)

    def test_cli_defaults_fingerprint_and_invalid_options(self):
        args = cli_args(['--alg', 'subflot_vlm'])
        self.assertEqual((args.lr, args.subflot_mu, args.subflot_mix_ratio), (.01, .5, .5))
        self.assertEqual((args.subflot_budget_ratio, args.subflot_mlp_groups), (.05, 32))
        self.assertEqual((args.weight_decay, args.warmup_ratio, args.subflot_lr_decay), (0., 0., 1.))
        fingerprint = _fingerprint(args)
        args.subflot_client_budgets = [.05] * 6
        self.assertNotEqual(fingerprint, _fingerprint(args))
        self.assertIn('PerturbedGradientDescent', subflot_config(args)['optimizer'])
        for flag, value in [('subflot_budget_ratio', 'nan'), ('subflot_budget_ratio', '1'),
                            ('subflot_mu', '-1'), ('subflot_mix_ratio', 'nan'),
                            ('subflot_mlp_groups', '0'), ('subflot_lr_decay', '0'),
                            ('weight_decay', '.1'), ('warmup_ratio', '.1'), ('local_epochs', '2')]:
            with self.subTest(flag=flag), patch('sys.stderr'), self.assertRaises(SystemExit):
                cli_args(['--alg', 'subflot_vlm', '--' + flag, value])


if __name__ == '__main__':
    unittest.main()
