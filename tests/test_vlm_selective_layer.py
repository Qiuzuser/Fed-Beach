"""Dynamic Selective Layer FT: gradients, joint masks, union aggregation, resume."""
import ast
import copy
import itertools
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from alg.VLM.selectivelayer_vlm import selectivelayer_vlm, probe_layers, train_selected, selective_config
from network.VLM.selective_vlm import block_index, is_projector, is_candidate, select_blocks, training_mode, load_candidate_state
from util.common.layer_selection import choose_layers
from util.vlm.evaluation import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_resume, load_vlm_checkpoint
from tests.test_vlm_fedavglora import llava_med, DummyHFModel, ROOT
from tests.test_vlm_fedsalora import cli_args


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Linear(4, 4)
        self.mlp = nn.Linear(4, 4)
        self.input_layernorm = nn.LayerNorm(4)
        self.post_attention_layernorm = nn.LayerNorm(4)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TinySelective(llava_med.LLaVAMedModel):
    def __init__(self, dtype=torch.float32):
        nn.Module.__init__(self)
        self.mode = 'selective'
        self.hf_model = DummyHFModel()
        self.hf_model.model.layers = nn.ModuleList([Block() for _ in range(4)])
        self.hf_model.model.embed_tokens = nn.Embedding(7, 4)
        self.hf_model.model.norm = nn.LayerNorm(4)
        self.hf_model.lm_head = nn.Linear(4, 7)
        self.hf_model.to(dtype)
        self._apply_mode('selective', 8, 16.)

    def logits(self, images):
        h = self.hf_model.model.mm_projector(images)
        for block in self.hf_model.model.layers:
            h = block(h)
        return self.hf_model.lm_head(self.hf_model.model.norm(h))

    def forward_loss(self, images, questions, answers, device):
        return F.cross_entropy(self.logits(images).float(), answers)


class Loader(list):
    def __init__(self, batches):
        super().__init__(batches)
        self.dataset = range(sum(len(b[1]) for b in batches))


def make_algorithm(dtype=torch.float32, **options):
    alg = selectivelayer_vlm.__new__(selectivelayer_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'selectivelayer_vlm'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [2, 6]
    for k, v in options.items():
        setattr(alg.args, k, v)
    model = TinySelective(dtype)
    alg.n_gpus, alg.gpu_models = 1, {0: model}
    opt = alg._make_optimizer([p for p in model.parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete, alg.early_stop_ref = True, .5
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    alg._init_selection()
    return alg


def loaders(dtype=torch.float32):
    batch = (torch.randn(2, 4).to(dtype), ['q1', 'q2'], torch.tensor([1, 6]))
    return [Loader([batch]), Loader([batch, batch, batch])]


class SelectiveVLMTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(57)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_original_block_scope_and_constructor_does_not_duplicate_7b_per_client(self):
        model = TinySelective()
        original_names = set(dict(model.hf_model.named_parameters()))
        training_mode(model, [0, 2])
        active = {n for n, p in model.hf_model.named_parameters() if p.requires_grad}
        expected = {n for n in original_names if block_index(n) in (0, 2) or is_projector(n)}
        self.assertEqual(active, expected)
        self.assertEqual(set(dict(model.hf_model.named_parameters())), original_names)
        self.assertTrue(any('layernorm' in n for n in active))
        self.assertEqual([l.training for l in model.hf_model.model.layers], [True, False, True, False])
        self.assertFalse(model.hf_model.model.vision_tower.training)
        with self.assertRaises(ValueError):
            select_blocks(model, [4])
        args = cli_args(['--alg', 'selectivelayer_vlm'])
        args.n_clients, args.train_sample_counts = 2, [2, 6]
        old = sys.modules.get('network.VLM.llava_med')
        sys.modules['network.VLM.llava_med'] = llava_med
        try:
            with patch.object(llava_med, 'build_llava_med', side_effect=lambda *a, **kw: TinySelective()), \
                    patch('torch.cuda.device_count', return_value=2):
                alg = selectivelayer_vlm(args)
        finally:
            if old is None:
                del sys.modules['network.VLM.llava_med']
            else:
                sys.modules['network.VLM.llava_med'] = old
        self.assertEqual(alg.client_adapters, [{}, {}])
        self.assertTrue(all(is_candidate(n) for n in alg.server_adapter))
        self.assertEqual(len(alg.block_keys), 4)
        # Optimizer starts with only the projector and no moment state.
        self.assertTrue(all(not state['state'] for state in alg.client_opt_states))

    def test_probe_independent_squared_norm_no_update_and_no_lingering_gradients(self):
        model = TinySelective()
        initial = copy.deepcopy(model.state_dict())
        reference = copy.deepcopy(model)
        batches = loaders()[1]
        expected = torch.zeros(4)
        training_mode(reference, list(range(4)))
        for x, q, y in batches:
            reference.zero_grad(set_to_none=True)
            reference.forward_loss(x, q, y, 'cpu').backward()
            for i, layer in enumerate(reference.hf_model.model.layers):
                expected[i] += sum(p.grad.square().sum().item() for p in layer.parameters())
        actual, stats = probe_layers(model, batches)
        torch.testing.assert_close(torch.tensor(actual), expected)
        self.assertEqual((stats['batches'], stats['samples']), (3, 6))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
        one, stats = probe_layers(model, batches, max_batches=1)
        torch.testing.assert_close(torch.tensor(one) * 3, torch.tensor(actual))
        self.assertEqual(stats['batches'], 1)

    def test_official_joint_objective_changes_selection_and_matches_exhaustive_search(self):
        scores = np.array([[8., 7., 0.], [0., 7., 8.]])
        self.assertEqual(choose_layers(scores, [1, 1], 0), [[0], [2]])
        actual = choose_layers(scores, [1, 1], 10)
        self.assertEqual(actual, [[1], [1]])
        def objective(mask):
            return (scores * mask).sum() - 10 * np.square(mask[0] - mask[1]).sum()
        feasible = [np.array(x).reshape(2, 3) for x in itertools.product((0, 1), repeat=6)
                    if sum(x[:3]) <= 1 and sum(x[3:]) <= 1]
        chosen = np.zeros_like(scores)
        for cid, selected in enumerate(actual):
            chosen[cid, selected] = 1
        self.assertEqual(objective(chosen), max(map(objective, feasible)))
        self.assertEqual([len(x) for x in choose_layers(np.zeros((2, 4)), [1, 3], 10)], [1, 3])

    def test_true_per_batch_sgd_matches_source_optimizer_and_only_selected_weights_change(self):
        alg = make_algorithm()
        model = alg.gpu_models[0]
        selected = [0, 2]
        reference = copy.deepcopy(model)
        initial = copy.deepcopy(model.state_dict())
        training_mode(reference, selected)
        opt_ref = torch.optim.SGD([p for p in reference.parameters() if p.requires_grad], lr=.01)
        data = loaders()[1]
        for x, q, y in data:
            opt_ref.zero_grad(set_to_none=True)
            reference.forward_loss(x, q, y, 'cpu').backward()
            opt_ref.step()
        select_blocks(model, selected)
        opt = alg._make_optimizer([p for p in model.parameters() if p.requires_grad])
        train_selected(model, data, selected, opt)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reference.state_dict()[key], rtol=0, atol=0)
            if not (is_projector(key.removeprefix('hf_model.')) or block_index(key.removeprefix('hf_model.')) in selected):
                torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(v, initial[k]) for k, v in model.state_dict().items()))
        self.assertEqual((opt.param_groups[0]['momentum'], opt.param_groups[0]['weight_decay']), (0, 0))

    def test_joint_preparation_once_reselection_gap_and_training_only_data(self):
        alg = make_algorithm(sel_gap=2, sel_balance=10.)
        data = loaders()
        initial = copy.deepcopy(alg.server_adapter)
        def scored(model, loader, cap):
            self.assertIn(loader, data)
            for key, value in model.hf_model.named_parameters():
                if key in initial:
                    torch.testing.assert_close(value, initial[key])
            return [2., 3., 1., 0.], dict(batches=1, samples=2, seconds=0.)
        with patch('alg.VLM.selectivelayer_vlm.probe_layers', side_effect=scored) as probe:
            alg.prepare_round(0, data)
            alg.prepare_round(0, data)
            self.assertEqual(probe.call_count, 2)
        self.assertEqual(alg.selected, [[1], [1]])
        self.assertEqual(alg.efficiency_state_dict()['upload_bytes'], 2 * 4 * 4)
        self.assertEqual(alg.efficiency_state_dict()['download_bytes'], 2 * 8)
        with self.assertRaises(RuntimeError):
            alg.server_eval([])
        for cid in (0, 1):
            alg.client_train(cid, data[cid], 0)
        alg.server_aggre()
        with patch('alg.VLM.selectivelayer_vlm.probe_layers') as probe:
            alg.prepare_round(1, data)
            probe.assert_not_called()
        with self.assertRaises(ValueError):
            make_algorithm().prepare_round(0, [data[0], data[0]])

    def test_union_layerwise_weighting_broadcast_gp_and_exact_bytes(self):
        alg = make_algorithm(torch.bfloat16, sel_client_budgets=[2, 2])
        initial = copy.deepcopy(alg.server_adapter)
        alg.selected, alg.prepared_round, alg.client_round = [[0, 1], [1, 2]], 0, [0, 0]
        for cid in (0, 1):
            alg.client_adapters[cid] = {k: torch.full_like(initial[k], 2 + cid * 4)
                                       for k in alg._keys_for(alg.selected[cid])}
            alg._record_upload(cid)
        alg.server_aggre()
        for key, value in alg.server_adapter.items():
            idx = block_index(key)
            if idx == 3:
                torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
            else:
                expected = 2 if idx == 0 else 6 if idx == 2 else 5
                torch.testing.assert_close(value, torch.full_like(value, expected))
        self.assertEqual(alg.client_adapters, [{}, {}])
        expected_upload = sum(sum(initial[k].numel() * 2 for k in alg._keys_for(s)) for s in alg.selected)
        expected_download = 2 * sum(initial[k].numel() * 2 for k in alg._keys_for([0, 1, 2]))
        state = alg.efficiency_state_dict()
        self.assertEqual((state['upload_bytes'], state['download_bytes']), (expected_upload, expected_download))
        self.assertEqual(alg.parameter_metrics()['private_params'], 0)
        def evaluate(model, *a, **kw):
            for key, p in model.hf_model.named_parameters():
                if key in alg.server_adapter:
                    torch.testing.assert_close(p, alg.server_adapter[key])
            self.assertEqual(kw['max_new_tokens'], alg.args.max_new_tokens)
            return 1., .3
        with patch('alg.VLM.selectivelayer_vlm.eval_vlm', side_effect=evaluate):
            self.assertEqual(alg.server_eval([]), alg.client_eval(0, []))
            self.assertEqual(alg.server_eval([]), alg.client_eval(1, []))

    def test_fp32_bf16_exact_resume_including_selection_rng_and_efficiency(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                alg = make_algorithm(dtype, sel_gap=2)
                data = loaders(dtype)
                def run(a, r):
                    a.prepare_round(r, data)
                    for cid in (0, 1):
                        a.client_train(cid, data[cid], r)
                    a.server_aggre()
                run(alg, 0)
                with tempfile.TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / 'selective.pth')
                    extra = dict(completed_round=1, efficiency=alg.efficiency_state_dict())
                    save_vlm_checkpoint(alg, path, extra)
                    save_vlm_checkpoint(alg, _last_ckpt(path), extra)
                    saved = torch.load(path, weights_only=False)
                    self.assertEqual(saved['client_adapters'], [{}, {}])
                    rng = torch.get_rng_state().clone()
                    run(alg, 1)
                    run(alg, 2)
                    resumed = make_algorithm(dtype, sel_gap=2)
                    resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
                    self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
                    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                    run(resumed, 1)
                    run(resumed, 2)
                    self.assertEqual(alg.selected, resumed.selected)
                    self.assertEqual(alg.last_scores, resumed.last_scores)
                    for key, value in alg.server_adapter.items():
                        torch.testing.assert_close(value, resumed.server_adapter[key], rtol=0, atol=0)
                    self.assertEqual(alg.efficiency_state_dict(), resumed.efficiency_state_dict())
                    load_vlm_checkpoint(resumed, path)
                    bad = resumed.training_state_dict()
                    bad['selected'][0] = [99]
                    with self.assertRaises(ValueError):
                        resumed.validate_training_state(bad)
                    bad = resumed.training_state_dict()
                    bad['optimizers'][0]['state'][0] = {'momentum_buffer': torch.ones(1)}
                    with self.assertRaises(ValueError):
                        resumed.validate_training_state(bad)
                    bad = resumed.training_state_dict()
                    bad['last_scores'][0][0] = float('nan')
                    with self.assertRaises(ValueError):
                        resumed.validate_training_state(bad)
                    resumed.args.sel_balance = 10
                    with self.assertRaises(ValueError):
                        load_vlm_resume(resumed, path)

    def test_cli_defaults_match_reference_and_entrypoint_prepares_before_training(self):
        args = cli_args(['--alg', 'selectivelayer_vlm'])
        self.assertEqual((args.lr, args.sel_layers, args.sel_balance, args.sel_gap, args.sel_batch), (.01, 1, 0, 1, -1))
        self.assertEqual((args.sel_lr_decay, args.sel_lr_decay_step, args.weight_decay, args.warmup_ratio), (1., 1, 0., 0.))
        self.assertEqual(selective_config(args)['optimizer'], 'torch.optim.SGD')
        before = _fingerprint(args)
        args.sel_batch = 1
        self.assertNotEqual(before, _fingerprint(args))
        for flag, value in [('sel_layers', '0'), ('sel_balance', 'nan'), ('sel_gap', '0'),
                            ('sel_batch', '0'), ('sel_lr_decay', 'nan'), ('sel_lr_decay_step', '0'),
                            ('weight_decay', '.1'), ('warmup_ratio', '.1'), ('local_epochs', '2')]:
            with self.subTest(flag=flag), patch('sys.stderr'), self.assertRaises(SystemExit):
                cli_args(['--alg', 'selectivelayer_vlm', '--' + flag, value])
        tree = ast.parse((ROOT / 'util/vlm/legacy.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_parallel_train_round')
        namespace = {'time': time}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'entrypoint', 'exec'), namespace)
        alg, data = make_algorithm(), loaders()
        result = namespace['_parallel_train_round'](alg, data, 0, 2)
        self.assertEqual(set(result), {0, 1})
        self.assertEqual(alg.prepared_round, 0)
        self.assertEqual(alg.client_round, [0, 0])


if __name__ == '__main__':
    unittest.main()
