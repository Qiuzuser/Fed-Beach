"""C2A official factorization, causal conditioning, federation and checkpoints."""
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

from alg.c2a_vlm import c2a_vlm, c2a_config
from network.c2a_vlm import C2AHyperNetwork, pool_context, prefix_mask
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.evalandprint_vlm import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_checkpoint, load_vlm_resume


class TinyC2A(llava_med.LLaVAMedModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.mode = 'c2a'
        self.hf_model = DummyHFModel()
        self.hf_model.model.config = SimpleNamespace(hidden_size=4)
        self.c2a_options = dict(task_dim=3, con_dim=2)
        for layer in self.hf_model.model.layers:
            layer.mlp = nn.Linear(4, 4)
        self._apply_mode('c2a', 8, 16., adapter_size=2)

    def forward_loss(self, images, questions, answers, device):
        hyper = self.hf_model.model.c2a_hypernet
        mask = torch.ones(images.shape[:2], dtype=torch.bool)
        mask[:, -1] = False
        hyper.set_context(mask)
        hidden = self.hf_model.model.mm_projector(images)
        for layer in self.hf_model.model.layers:
            hidden = hidden + layer.mlp(hidden)
        return (hidden[:, -1] - answers).square().mean()


def make_algorithm():
    alg = c2a_vlm.__new__(c2a_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'c2a_vlm', '--adapter_size', '2', '--c2a_task_dim', '3', '--c2a_con_dim', '2'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyC2A()}
    opt = alg._make_optimizer([p for p in alg.gpu_models[0].parameters() if p.requires_grad])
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
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    return alg


class C2ATests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_scope_shared_identity_generated_weights_and_parameter_count(self):
        model = TinyC2A()
        hyper = model.hf_model.model.c2a_hypernet
        expected = {n for n, p in model.named_parameters() if 'mm_projector' in n or '.c2a_hypernet.' in n}
        self.assertEqual(expected, {n for n, p in model.named_parameters() if p.requires_grad})
        self.assertTrue(all(layer.mlp.hypernetwork is hyper for layer in model.hf_model.model.layers))
        self.assertEqual(len([n for n, p in model.named_parameters() if n.endswith('hyper_lower')]), 1)
        self.assertFalse(hasattr(hyper, 'dist_tokens'))
        self.assertFalse(hasattr(hyper, 'client_tokens'))
        copied = copy.deepcopy(model)
        self.assertIs(copied.hf_model.model.layers[0].mlp.hypernetwork, copied.hf_model.model.c2a_hypernet)
        self.assertIsNot(copied.hf_model.model.c2a_hypernet, hyper)
        down, up, b1, b2 = hyper.generate(torch.randn(1, 4), 0)
        torch.testing.assert_close(up, down.transpose(-1, -2), rtol=0, atol=0)
        self.assertNotIsInstance(down, nn.Parameter)
        self.assertTrue(down.requires_grad)
        full = C2AHyperNetwork(4096, 32)
        self.assertEqual(sum(p.numel() for p in full.parameters()), 237848)
        with self.assertRaises(ValueError):
            model.load_trainable_state_dict({})
        with self.assertRaises(RuntimeError):
            model.hf_model.model.layers[0].mlp(torch.randn(2, 3, 4))

    def test_factorized_hypernetwork_matches_source_and_corrects_view_to_transpose(self):
        source = Path('/data/zlh/code/VLM/c2a/blocks.py')
        if not source.exists():
            self.skipTest('optional official checkout not present')
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == 'HyperAdapterNetworks')
        env = {'torch': torch, 'nn': nn}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), env)
        cfg = SimpleNamespace(hidden_size=7, num_hidden_layers=3, num_labels=2)
        original = env['HyperAdapterNetworks'](cfg, task_dim=8, rank=2, con_dim=3)
        original.dist_tokens.weight.data.zero_()
        original.dist_tokens.bias.data.zero_()
        original.dist_stats = torch.zeros(1, 2)
        ours = C2AHyperNetwork(7, 3, rank=2, task_dim=8, con_dim=3)
        ours.load_state_dict({k: v for k, v in original.state_dict().items() if not k.startswith('dist_tokens.')})
        features = torch.randn(4, 7)
        # Supply the source's pooled vector to isolate weight-generation parity.
        context = F.normalize(features, dim=-1).mean(0, keepdim=True)
        for index in range(3):
            with patch.object(torch.Tensor, 'cuda', lambda t: t):
                old_down, old_up, old_b1, old_b2 = original(features, index)
            down, up, b1, b2 = ours.generate(context, index)
            torch.testing.assert_close(down, old_down, rtol=0, atol=0)
            torch.testing.assert_close(b1, old_b1, rtol=0, atol=0)
            torch.testing.assert_close(b2, old_b2, rtol=0, atol=0)
            torch.testing.assert_close(up, old_down.transpose(-1, -2), rtol=0, atol=0)
            self.assertFalse(torch.equal(up, old_up))  # Published view is not a transpose.
        x = torch.randn(2, 5, 7, requires_grad=True)
        mask = torch.ones(2, 5, dtype=torch.bool)
        mask[:, -2:] = False
        ours.set_context(mask)
        actual = ours.adapt(x, 1)
        down, up, b1, b2 = ours.generate(pool_context(x, mask), 1)
        reference = x + F.gelu(x @ down + b1) @ down.transpose(-1, -2) + b2
        torch.testing.assert_close(actual, reference)
        variables = [x, *ours.parameters()]
        ga = torch.autograd.grad(actual.square().mean(), variables, retain_graph=True)
        gr = torch.autograd.grad(reference.square().mean(), variables)
        for a, b in zip(ga, gr):
            torch.testing.assert_close(a, b)

    def test_context_pool_masks_future_answers_and_padding(self):
        attention = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
        labels = torch.tensor([[-100, -100, -100, 4, -100, -100], [-100, -100, 6, 7, -100, -100]])
        mask = prefix_mask(attention, labels)
        self.assertEqual(mask.sum(-1).tolist(), [3, 2])
        h = torch.randn(2, 6, 4, requires_grad=True)
        pooled = pool_context(h, mask)
        ref = torch.stack([F.normalize(h[i, mask[i]], dim=-1).mean(0) for i in (0, 1)]).mean(0, keepdim=True)
        torch.testing.assert_close(pooled, ref)
        corrupted = h.detach().clone()
        corrupted[~mask] = float('nan')
        torch.testing.assert_close(pool_context(corrupted, mask), pooled)
        pooled.sum().backward()
        self.assertTrue(h.grad[~mask].eq(0).all())
        torch.testing.assert_close(pool_context(h.flip(0), mask.flip(0)), pooled)
        torch.testing.assert_close(pool_context(torch.zeros_like(h), mask), torch.zeros(1, 4))
        with self.assertRaises(ValueError):
            prefix_mask(attention, torch.full_like(labels, -100))

    def test_sample_weighted_hypernetwork_aggregation_and_actual_payload(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            for value in state.values():
                value.fill_(2 + cid * 4)
        with self.assertRaises(RuntimeError):
            alg.server_aggre()
        alg.client_round = [0, 0]
        alg.server_aggre()
        self.assertEqual(alg.client_weight, [.25, .75])
        for key, value in alg.server_adapter.items():
            self.assertTrue(alg._is_shared_key(key))
            torch.testing.assert_close(value, torch.full_like(value, 5.))
            for state in alg.client_adapters:
                torch.testing.assert_close(state[key], value)
        n = sum(v.numel() for v in alg.server_adapter.values())
        self.assertEqual(alg.global_private_parameter_counts(), (n, 0))
        self.assertEqual(alg.communication_upload_bytes(0), n * 4)
        self.assertEqual(alg.communication_download_bytes(0), n * 4)
        # Generated adapters never appear in state or communication.
        model = alg.gpu_models[0]
        model.hf_model.model.c2a_hypernet.set_context(torch.ones(2, 3, dtype=torch.bool), prefill=True)
        with torch.no_grad():
            for layer in model.hf_model.model.layers:
                layer.mlp(torch.randn(2, 3, 4))
        self.assertEqual(set(model.trainable_state_dict()), set(alg.server_adapter))
        model.load_trainable_state_dict(alg.server_adapter)
        self.assertEqual(model.hf_model.model.c2a_hypernet.phase, 'idle')

    def test_fresh_official_adamw_per_round_and_exact_resume(self):
        torch.manual_seed(43)
        alg = make_algorithm()
        batch = (torch.randn(2, 3, 4), [], torch.randn(2, 4))
        for cid in (0, 1):
            alg.client_train(cid, [batch, batch], 0)
        state = alg.client_opt_states[0]
        self.assertEqual({s['step'].item() for s in state['state'].values()}, {2})
        group = state['param_groups'][0]
        self.assertEqual((group['lr'], group['betas'], group['eps'], group['weight_decay']),
                         (3e-4, (.9, .999), 1e-8, .01))
        self.assertEqual(len(state['param_groups']), 1)  # Includes bias decay, as source.
        self.assertEqual(alg.client_scheduler_states, [None, None])
        with self.assertRaises(ValueError):
            alg.client_train(0, [batch], 0)
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'c2a.pth')
            extra = {'completed_round': 1, 'efficiency': alg.efficiency_state_dict()}
            save_vlm_checkpoint(alg, path, extra)
            save_vlm_checkpoint(alg, _last_ckpt(path), extra)
            rng = torch.get_rng_state().clone()
            for cid in (0, 1):
                alg.client_train(cid, [batch], 1)
                self.assertEqual({s['step'].item() for s in alg.client_opt_states[cid]['state'].values()}, {1})
            alg.server_aggre()
            resumed = make_algorithm()
            resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
            self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            for cid in (0, 1):
                resumed.client_train(cid, [batch], 1)
            resumed.server_aggre()
            for key, value in alg.server_adapter.items():
                torch.testing.assert_close(resumed.server_adapter[key], value, rtol=0, atol=0)
            self.assertEqual(resumed.efficiency_state_dict(), alg.efficiency_state_dict())
            load_vlm_checkpoint(resumed, path)
            resumed.args.c2a_con_dim = 64
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                load_vlm_checkpoint(resumed, path)

    def test_global_personal_evaluation_same_broadcast_state_and_no_private_context(self):
        alg = make_algorithm()
        batch = (torch.randn(2, 3, 4), [], torch.randn(2, 4))
        for cid in (0, 1):
            alg.client_train(cid, [batch], 0)
        alg.server_aggre()
        def evaluate(model, data, *a, **kw):
            return model.forward_loss(*data, 'cpu').detach().item(), 0.
        alg.args.max_new_tokens = 7
        with patch('alg.c2a_vlm.eval_vlm', side_effect=evaluate) as called:
            global_result = alg.server_eval(batch)
            for cid in (0, 1):
                self.assertEqual(alg.client_eval(cid, batch), global_result)
            self.assertTrue(all(call.kwargs['max_new_tokens'] == 7 for call in called.call_args_list))
        self.assertEqual(alg.gpu_models[0].hf_model.model.c2a_hypernet.phase, 'idle')
        with patch('alg.c2a_vlm.eval_vlm', side_effect=RuntimeError('evaluation failed')):
            with self.assertRaisesRegex(RuntimeError, 'evaluation failed'):
                alg.client_eval(0, batch)
        self.assertEqual(alg.gpu_models[0].hf_model.model.c2a_hypernet.phase, 'idle')

    def test_cli_defaults_and_fingerprint(self):
        args = cli_args(['--alg', 'c2a_vlm'])
        self.assertEqual((args.adapter_size, args.c2a_task_dim, args.c2a_con_dim), (16, 8, 32))
        self.assertEqual((args.lr, args.weight_decay, args.warmup_ratio), (.0003, .01, 0.))
        self.assertIsNone(c2a_config(args)['label_embedding'])
        before = _fingerprint(args)
        args.c2a_con_dim = 64
        self.assertNotEqual(before, _fingerprint(args))
        for key, value in [('adapter_size', '0'), ('c2a_con_dim', '0'), ('c2a_task_dim', '-1'),
                           ('lr', 'nan'), ('weight_decay', '-1'), ('local_epochs', '2'), ('warmup_ratio', '.1')]:
            with self.subTest(key=key), patch('sys.stderr'), self.assertRaises(SystemExit):
                cli_args(['--alg', 'c2a_vlm', '--' + key, value])


if __name__ == '__main__':
    unittest.main()
