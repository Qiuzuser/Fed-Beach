"""TRIP-LLaVA routing, prompt budget, KL direction and federated state."""
import ast
import copy
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from alg.VLM.trip_vlm import trip_vlm, trip_config, EXPERT_KEY
from network.common.trip_routing import cluster_tokens, match_experts
from network.VLM.trip_vlm import TRIPInputPrompts, reverse_kl
from network.VLM.fedpgp_vlm import insert_after_image
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.vlm.evaluation import (
    _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_checkpoint, load_vlm_resume,
)


class TinyTRIP(llava_med.LLaVAMedModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.mode, self.n_prompt = 'trip', 16
        self.hf_model = DummyHFModel()
        self.hf_model.config = SimpleNamespace(hidden_size=4)
        self.hf_model.get_vision_tower = lambda: SimpleNamespace(config=SimpleNamespace(hidden_size=4))
        self._apply_mode('trip', 8, 16.)

    def forward_trip_objective(self, images, questions, answers, device, coefficient, chunk_tokens):
        layer = self.hf_model.model.mm_projector
        prediction = layer(images + self.trip_prompt.experts.mean((0, 1)))
        task = (prediction - answers).square().mean()
        anchor = reverse_kl(prediction, layer(images))
        return dict(task_loss=task, anchor_loss=anchor, weighted_regularization=coefficient * anchor,
                    total_loss=task + coefficient * anchor)


def make_algorithm():
    alg = trip_vlm.__new__(trip_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'trip_vlm'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyTRIP()}
    opt = alg._make_optimizer([alg.gpu_models[0].trip_prompt.experts])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None] * 2
    state = alg.gpu_models[0].trainable_state_dict()
    alg.server_adapter = copy.deepcopy(state)
    alg.client_adapters = [copy.deepcopy(state) for _ in range(2)]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete = True
    alg.early_stop_ref = .5
    alg.completed_rounds, alg.client_round = 0, [-1, -1]
    alg.last_train_components = {}
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    return alg


class TRIPVLMTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_frozen_scope_budget_independent_experts_and_strict_snapshot(self):
        model = TinyTRIP()
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad], [EXPERT_KEY])
        self.assertEqual(model.trip_prompt.experts.shape, (4, 4, 4))
        self.assertEqual(model.count_trainable_params()[0], 16 * 4)
        before = model.trip_prompt.experts[1:].detach().clone()
        with torch.no_grad():
            model.trip_prompt.experts[0].add_(1)
        torch.testing.assert_close(model.trip_prompt.experts[1:], before, rtol=0, atol=0)
        keys = model.trip_prompt.route_keys
        self.assertFalse(keys.requires_grad)
        self.assertNotIn('route_keys', dict(model.trip_prompt.named_parameters()))
        torch.testing.assert_close(keys @ keys.T, torch.eye(4), rtol=1e-6, atol=1e-6)
        state = model.trainable_state_dict()
        state[EXPERT_KEY].zero_()
        self.assertGreater(model.trip_prompt.experts.abs().sum(), 0)
        with self.assertRaises(ValueError):
            model.load_trainable_state_dict({**state, 'mm_projector': keys})
        self.assertEqual(TRIPInputPrompts(32, 4096, 1024).experts.shape, (4, 8, 4096))

    def test_image_local_routing_and_mixture_before_embedding_insertion(self):
        bank = TRIPInputPrompts(16, 6, 6, seed=2, cache_size=1)
        tokens = torch.randn(3, 19, 6, requires_grad=True)
        initial_rng = torch.get_rng_state().clone()
        prompt, weights = bank(tokens)
        torch.testing.assert_close(torch.get_rng_state(), initial_rng)
        torch.testing.assert_close(weights.sum(1), torch.ones(3))
        torch.testing.assert_close(prompt, (weights[:, :, None, None] * bank.experts).sum(1))
        torch.testing.assert_close(bank.route(tokens.flip(0)), weights.flip(0), rtol=0, atol=0)
        self.assertLessEqual(len(bank._route_cache), 1)
        ids = torch.tensor([[1, -200, 4], [1, -200, 5], [1, -200, 6]])
        embeds = torch.randn(3, 6, 6, dtype=torch.bfloat16)
        mask = torch.ones(3, 6, dtype=torch.long)
        labels = torch.full_like(mask, -100)
        result, _, targets = insert_after_image(prompt, ids, torch.ones_like(ids), embeds, mask, labels)
        torch.testing.assert_close(result[:, 5:9], prompt.bfloat16())
        self.assertTrue(targets.eq(-100).all())
        result.float().sum().backward()
        expected = weights.sum(0)[:, None, None].expand_as(bank.experts)
        torch.testing.assert_close(bank.experts.grad, expected, rtol=1e-6, atol=1e-6)
        self.assertIsNone(tokens.grad)
        self.assertIsNone(bank.route_keys.grad)
        # The same tokens use separate cached train/inference capacity policies.
        with patch('network.VLM.trip_vlm.cluster_tokens', wraps=cluster_tokens) as clustered:
            bank._route_cache.clear()
            bank.route(tokens[:1], training=False)
            self.assertEqual(clustered.call_args.args[2], 2.)

    def test_clustering_and_matching_against_actual_official_functions(self):
        source = Path('/data/zlh/code/CLIP/TRIP/utils/generate_weights_multi.py')
        if not source.exists():
            self.skipTest('optional official checkout not present')
        functions = {n.name: n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)}
        names = ['initialize_farthest_point', 'capacity_constrained_assignment', 'balanced_kmeans_lagrangian']
        env = {'torch': torch}
        exec(compile(ast.Module(body=[functions[n] for n in names], type_ignores=[]), str(source), 'exec'), env)
        for seed in (0, 13, 42):
            tokens = torch.randn(19, 6, generator=torch.Generator().manual_seed(seed))
            for capacity in (1., 2.):
                actual = cluster_tokens(tokens, 4, capacity, seed=seed)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    expected = env['balanced_kmeans_lagrangian'](tokens, capacity, 4, eta=1e-4)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
        keys = torch.eye(3)
        torch.testing.assert_close(match_experts(keys[[2, 0, 1]], keys, torch.tensor([1., 3., 2.])),
                                   torch.tensor([.5, 1/3, 1/6]))

    def test_reverse_kl_direction_value_and_gradients(self):
        logits = torch.tensor([[1., 4., -2.], [3., 1., 0.]], requires_grad=True)
        teacher = torch.tensor([[3., -2., 1.], [0., 1., 3.]], requires_grad=True)
        loss = reverse_kl(logits, teacher)
        p, q = logits.softmax(-1), teacher.detach().softmax(-1)
        expected = (p * (p.log() - q.log())).sum(-1).mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, logits, retain_graph=True)[0],
                                   torch.autograd.grad(expected, logits)[0])
        forward = F.kl_div(logits.log_softmax(-1), q, reduction='batchmean')
        self.assertFalse(torch.isclose(loss, forward))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_weighted_aggregation_preserves_expert_identity_and_communicates_only_bank(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            for expert in range(4):
                state[EXPERT_KEY][expert].fill_(2 + 4 * cid + 10 * expert)
        keys = alg.router_state_dict()['route_keys']
        with self.assertRaises(RuntimeError):
            alg.server_aggre()
        alg.client_round = [0, 0]
        alg.server_aggre()
        for expert in range(4):
            torch.testing.assert_close(alg.server_adapter[EXPERT_KEY][expert], torch.full((4, 4), 5. + 10 * expert))
        for state in alg.client_adapters:
            torch.testing.assert_close(state[EXPERT_KEY], alg.server_adapter[EXPERT_KEY])
        torch.testing.assert_close(alg.router_state_dict()['route_keys'], keys, rtol=0, atol=0)
        alg.load_router_state_dict({'route_keys': keys.clone().requires_grad_()})
        self.assertFalse(alg.gpu_models[0].trip_prompt.route_keys.requires_grad)
        self.assertEqual(alg.global_private_parameter_counts(), (64, 0))
        self.assertEqual(alg.communication_upload_bytes(0), 256)
        self.assertEqual(alg.communication_download_bytes(0), 256)
        second = copy.deepcopy(alg.gpu_models[0])
        second.trip_prompt.route_keys[0].neg_()
        alg.gpu_models[1] = second
        with self.assertRaises(ValueError):
            alg.router_state_dict()

    def test_optimizer_reset_schedule_and_exact_resume_with_static_keys(self):
        torch.manual_seed(19)
        alg = make_algorithm()
        batch = (torch.randn(2, 4), [], torch.randn(2, 4))
        for cid in (0, 1):
            alg.client_train(cid, [batch, batch], 0)
        torch.testing.assert_close(alg.client_adapters[0][EXPERT_KEY], alg.client_adapters[1][EXPERT_KEY], rtol=0, atol=0)
        self.assertEqual(alg.client_opt_states[0]['state'][0]['step'], 2)
        with self.assertRaises(ValueError):
            alg.client_train(0, [batch], 0)
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'trip.pth')
            extra = {'completed_round': 1, 'efficiency': alg.efficiency_state_dict()}
            save_vlm_checkpoint(alg, _last_ckpt(path), extra)
            save_vlm_checkpoint(alg, path, extra)
            for cid in (0, 1):
                alg.client_train(cid, [batch], 1)
                opt = alg.client_opt_states[cid]
                self.assertEqual(opt['state'][0]['step'], 1)
                self.assertEqual(opt['param_groups'][0]['lr'], .0004)
                self.assertEqual(opt['param_groups'][0]['betas'], (.9, .98))
                self.assertEqual(opt['param_groups'][0]['eps'], 1e-7)
            alg.server_aggre()
            resumed = make_algorithm()
            resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
            resumed.gpu_models[0].trip_prompt.route_keys.zero_()
            self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
            torch.testing.assert_close(resumed.router_state_dict()['route_keys'], alg.router_state_dict()['route_keys'])
            for cid in (0, 1):
                resumed.client_train(cid, [batch], 1)
            resumed.server_aggre()
            torch.testing.assert_close(resumed.server_adapter[EXPERT_KEY], alg.server_adapter[EXPERT_KEY], rtol=0, atol=0)
            self.assertEqual(resumed.efficiency_state_dict(), alg.efficiency_state_dict())
            resumed.gpu_models[0].trip_prompt.route_keys.zero_()
            load_vlm_checkpoint(resumed, path)
            torch.testing.assert_close(resumed.router_state_dict()['route_keys'], alg.router_state_dict()['route_keys'])
            resumed.args.trip_capacity_infer = 1.5
            with self.assertRaises(ValueError):
                load_vlm_resume(resumed, path)

    def test_cli_defaults_budget_and_fingerprint(self):
        args = cli_args(['--alg', 'trip_vlm'])
        self.assertEqual((args.n_prompt, args.trip_experts), (16, 4))
        self.assertEqual((args.lr, args.weight_decay, args.warmup_ratio, args.trip_gamma), (.0005, .01, 0., .8))
        recipe = trip_config(args)
        self.assertEqual(recipe['tokens_per_expert'], 4)
        self.assertEqual(recipe['anchor_coefficient'], 1.)
        before = _fingerprint(args)
        args.trip_gamma = .9
        self.assertNotEqual(before, _fingerprint(args))
        self.assertEqual(trip_config(cli_args(['--alg', 'trip_vlm', '--n_prompt', '32']))['tokens_per_expert'], 8)
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            cli_args(['--alg', 'trip_vlm', '--n_prompt', '15'])


if __name__ == '__main__':
    unittest.main()
