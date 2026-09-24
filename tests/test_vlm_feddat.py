"""FedDAT: official adapter/optimizer, alternating MKD, private state and resume."""
import ast
import copy
from pathlib import Path
import tempfile
import threading
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from alg.feddat_vlm import feddat_vlm, feddat_config, feddat_scheduler, train_feddat_vlm
from network.feddat_vlm import FedDATAdapter, distillation_loss, stage_objective
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.evalandprint_vlm import (
    _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_checkpoint, load_vlm_resume,
)


class TinyDAT(llava_med.LLaVAMedModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.mode = 'feddat'
        self.hf_model = DummyHFModel()
        self.hf_model.config = self.hf_model.model.config = SimpleNamespace(hidden_size=4)
        self.hf_model.lm_head = nn.Linear(4, 7)
        for layer in self.hf_model.model.layers:
            layer.mlp = nn.Linear(4, 4)
        self._apply_mode('feddat', 8, 16., adapter_size=2)

    def prepare_feddat_batch(self, images, questions, answers):
        return images, answers

    def forward_feddat_logits(self, batch):
        images, targets = batch
        hidden = self.hf_model.model.mm_projector(images)
        for layer in self.hf_model.model.layers:
            hidden = hidden + layer.mlp(hidden)
        return self.hf_model.lm_head(hidden), targets


def make_algorithm():
    alg = feddat_vlm.__new__(feddat_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'feddat_vlm'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyDAT()}
    model = alg.gpu_models[0]
    opt = alg._make_optimizer([p for p in model.parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None] * 2
    state = model.trainable_state_dict()
    alg.server_adapter = {k: v.clone() for k, v in state.items() if alg._is_global_key(k)}
    alg.client_adapters = [copy.deepcopy(state) for _ in range(2)]
    alg.client_frozen_adapters = [model.feddat_frozen_state_dict() for _ in range(2)]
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


class FedDATTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_scope_official_adapter_and_frozen_snapshots(self):
        model = TinyDAT()
        expected = {n for n, p in model.named_parameters()
                    if 'mm_projector' in n or '.adapter_s.' in n or '.adapter_c.' in n}
        self.assertEqual(expected, {n for n, p in model.named_parameters() if p.requires_grad})
        for layer in model.hf_model.model.layers:
            dat = layer.mlp
            self.assertIsInstance(dat.adapter_s.act, nn.ReLU)
            self.assertTrue(dat.adapter_s.up.bias.eq(0).all())
            self.assertGreater(dat.adapter_s.up.weight.abs().sum(), 0)
            self.assertFalse(torch.equal(dat.adapter_s.up.weight, dat.adapter_c.up.weight))
            for shared, frozen in zip(dat.adapter_s.parameters(), dat.adapter_s_hat.parameters()):
                torch.testing.assert_close(shared, frozen, rtol=0, atol=0)
                self.assertFalse(frozen.requires_grad)
            x = torch.randn(2, 4)
            h = dat.mlp(x)
            dat.set_mode('personal')
            torch.testing.assert_close(dat(x), h + .5 * dat.adapter_s_hat(h) + .5 * dat.adapter_c(h))
            dat.set_mode('global')
            torch.testing.assert_close(dat(x), h + dat.adapter_s(h))
        hats = model.feddat_frozen_state_dict()
        modified = {k: v + .2 for k, v in model.trainable_state_dict().items()}
        model.load_trainable_state_dict(modified)
        for key, hat in model.feddat_frozen_state_dict().items():
            torch.testing.assert_close(hat, hats[key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model.load_trainable_state_dict({**modified, **hats})
        with self.assertRaises(ValueError):
            model.load_feddat_frozen_state_dict({})
        model._update_feddat_hat()
        for key, hat in model.feddat_frozen_state_dict().items():
            torch.testing.assert_close(hat, modified[key.replace('.adapter_s_hat.', '.adapter_s.')])

    def test_constructor_synchronizes_shared_private_and_frozen_replicas(self):
        args = cli_args(['--alg', 'feddat_vlm'])
        args.n_clients = 2
        previous = sys.modules.get('network.llava_med')
        # Restore only this entry. patch.dict(sys.modules) would also unload
        # freshly imported torch._dynamo after AdamW registers native operators,
        # making the next optimizer fail with duplicate operator registration.
        sys.modules['network.llava_med'] = llava_med
        try:
            with patch.object(llava_med, 'build_llava_med', side_effect=lambda *a, **kw: TinyDAT()), \
                    patch('torch.cuda.device_count', return_value=2):
                alg = feddat_vlm(args)
        finally:
            if previous is None:
                sys.modules.pop('network.llava_med', None)
            else:
                sys.modules['network.llava_med'] = previous
        self.assertTrue(all(alg._is_global_key(k) for k in alg.server_adapter))
        for model in alg.gpu_models.values():
            for key, value in model.trainable_state_dict().items():
                torch.testing.assert_close(value, alg.client_adapters[0][key], rtol=0, atol=0)
            for key, value in model.feddat_frozen_state_dict().items():
                torch.testing.assert_close(value, alg.server_adapter[key.replace('.adapter_s_hat.', '.adapter_s.')],
                                           rtol=0, atol=0)

    def test_adapter_matches_actual_official_forward_and_initialization_distribution(self):
        source = Path('/data/zlh/code/VLM/FedDAT/src/modeling/models/adapter.py')
        if not source.exists():
            self.skipTest('optional official checkout not present')
        tree = ast.parse(source.read_text())
        body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        env = {'torch': torch, 'nn': nn, 'F': F}
        exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), env)
        with patch('builtins.print'):
            official = env['Adapter']('adapter_1', 'cpu', model_dim=64, adapter_reduction_factor=16)
        actual = FedDATAdapter(64, 4)
        actual.down.load_state_dict(official.adapter_1_down.state_dict())
        actual.up.load_state_dict(official.adapter_1_up.state_dict())
        official.active_adapter_down, official.active_adapter_up = official.adapter_1_down, official.adapter_1_up
        x = torch.randn(2, 5, 64)
        torch.testing.assert_close(actual(x), official(x, torch.zeros_like(x)), rtol=0, atol=0)
        large = FedDATAdapter(512, 32)
        for layer in (large.down, large.up):
            self.assertAlmostEqual(layer.weight.std().item(), .02, delta=.001)
            self.assertTrue(layer.bias.eq(0).all())
        # 32 Mistral blocks, two trainable branches; frozen hat is NOT trainable.
        one = 2 * 4096 * 256 + 256 + 4096
        self.assertEqual(one * 32, 67248128)
        self.assertEqual(one * 32 * 2 + 20979712, 155475968)

    def test_reverse_kl_temperature_value_gradient_and_no_teacher_gradient(self):
        logits = torch.tensor([[1., 4., -2.], [3., 1., 0.]], requires_grad=True)
        teacher = torch.tensor([[3., -2., 1.], [0., 1., 3.]], requires_grad=True)
        p, q = (logits / 3).softmax(-1), (teacher.detach() / 3).softmax(-1)
        expected = (p * (p.log() - q.log())).sum(-1).mean() * 9
        actual = distillation_loss(logits, teacher)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                                   torch.autograd.grad(expected, logits)[0])
        code_direction = F.kl_div((logits / 3).log_softmax(-1), q, reduction='batchmean') * 9
        self.assertFalse(torch.isclose(actual, code_direction))
        targets = torch.tensor([0, 2])
        loss, ce, kd = stage_objective(logits, targets, teacher)
        torch.testing.assert_close(loss, (F.cross_entropy(logits, targets) + actual) / 2)
        loss.backward()
        self.assertIsNone(teacher.grad)

    def test_two_sequential_updates_branch_gradients_and_cached_targets(self):
        torch.manual_seed(5)
        alg = make_algorithm()
        model = alg.gpu_models[0]
        params = dict(model.hf_model.named_parameters())
        before = {k: p.detach().clone() for k, p in params.items()}
        opt = alg.gpu_optimizers[0]
        for group in opt.param_groups:
            group['lr'] = .05  # Enlarge updates to expose accidental stale projector graphs.
        scheduler = feddat_scheduler(opt, 1, warmup_ratio=0)
        batch = (torch.randn(2, 4), [], torch.tensor([1, 6]))
        forwards, gradients, objectives = [], [], []
        forward, step = model.forward_feddat_logits, opt.step
        def observed_forward(data):
            logits, targets = forward(data)
            forwards.append((model.hf_model.model.layers[0].mlp._mode, torch.is_grad_enabled(),
                             logits.detach().clone(), params['model.mm_projector.0.weight'].detach().clone()))
            return logits, targets
        def observed_step(*args, **kwargs):
            gradients.append({k: p.grad.detach().clone() for k, p in params.items() if p.grad is not None})
            return step(*args, **kwargs)
        def observed_objective(logits, targets, teacher, coefficient, temperature):
            objectives.append(teacher.detach().clone())
            return stage_objective(logits, targets, teacher, coefficient, temperature)
        with patch.object(model, 'forward_feddat_logits', side_effect=observed_forward), \
                patch.object(opt, 'step', side_effect=observed_step), \
                patch('alg.feddat_vlm.stage_objective', side_effect=observed_objective):
            parts = train_feddat_vlm(model, [batch], opt, scheduler, 'cpu')
        self.assertEqual([(a, b) for a, b, _, _ in forwards], [('dat', False), ('global', True), ('dat', True)])
        self.assertEqual(len(gradients), 2)
        for phase, grad in enumerate(gradients):
            active = '.adapter_s.' if phase == 0 else '.adapter_c.'
            expected = {k for k in params if active in k or 'mm_projector' in k}
            self.assertEqual(set(grad), expected)
            self.assertGreater(sum(g.abs().sum() for k, g in grad.items() if active in k), 0)
        torch.testing.assert_close(objectives[0], forwards[0][2], rtol=0, atol=0)
        torch.testing.assert_close(objectives[1], forwards[1][2], rtol=0, atol=0)
        self.assertFalse(torch.equal(forwards[1][3], forwards[2][3]))
        for k, p in params.items():
            if '.adapter_s.' not in k and '.adapter_c.' not in k and 'mm_projector' not in k:
                torch.testing.assert_close(p, before[k], rtol=0, atol=0)
        self.assertEqual(scheduler.last_epoch, 2)
        self.assertAlmostEqual(parts['total_loss'], parts['shared_loss'] + parts['personal_loss'], places=6)
        self.assertTrue(all(p.requires_grad for k, p in params.items() if '.adapter_c.' in k or '.adapter_s.' in k))
        self.assertTrue(all(p.grad is None for p in params.values()))

    def test_source_optimizer_groups_and_polynomial_scheduler(self):
        from transformers import get_polynomial_decay_schedule_with_warmup
        alg = make_algorithm()
        opt = alg.gpu_optimizers[0]
        named = {id(p): n for n, p in alg.gpu_models[0].named_parameters()}
        for group in opt.param_groups:
            self.assertEqual((group['betas'], group['eps'], group['lr']), ((.9, .98), 1e-8, 1e-4))
            self.assertTrue(all(('bias' in named[id(p)]) == (group['weight_decay'] == 0) for p in group['params']))
        for batches in (1, 3, 20):
            ours_opt = torch.optim.AdamW([nn.Parameter(torch.ones(1))], lr=1e-4)
            ref_opt = torch.optim.AdamW([nn.Parameter(torch.ones(1))], lr=1e-4)
            ours = feddat_scheduler(ours_opt, batches)
            reference = get_polynomial_decay_schedule_with_warmup(
                ref_opt, int(15 * batches * .1), 15 * batches, lr_end=0, power=1)
            for _ in range(15 * batches + 2):
                self.assertAlmostEqual(ours.get_last_lr()[0], reference.get_last_lr()[0], places=15)
                ours_opt.step()
                ref_opt.step()
                ours.step()
                reference.step()

    def test_equal_shared_aggregation_keeps_private_and_round_start_hat(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            for key, value in state.items():
                value.fill_(2 + 4 * cid if alg._is_global_key(key) else 20 + cid)
            for value in alg.client_frozen_adapters[cid].values():
                value.fill_(30 + cid)
        private = [{k: v.clone() for k, v in state.items() if '.adapter_c.' in k} for state in alg.client_adapters]
        hats = alg.frozen_state_dict()
        with self.assertRaises(RuntimeError):
            alg.server_aggre()
        alg.client_round = [0, 0]
        alg.server_aggre()
        self.assertEqual(alg.client_weight, [.5, .5])  # Sample counts deliberately unequal.
        for key, value in alg.server_adapter.items():
            torch.testing.assert_close(value, torch.full_like(value, 4.))
            self.assertTrue(alg._is_global_key(key))
        for cid in (0, 1):
            for key, value in private[cid].items():
                torch.testing.assert_close(alg.client_adapters[cid][key], value, rtol=0, atol=0)
            for key, value in hats[cid].items():
                torch.testing.assert_close(alg.client_frozen_adapters[cid][key], value, rtol=0, atol=0)
        shared = sum(v.numel() for v in alg.server_adapter.values())
        local = sum(v.numel() for v in private[0].values())
        self.assertEqual(alg.global_private_parameter_counts(), (shared, local))
        self.assertEqual(alg.communication_upload_bytes(0), shared * 4)
        self.assertEqual(alg.communication_download_bytes(0), shared * 4)
        # G/U ignores all private branches, even if their contents are invalid.
        model = alg.gpu_models[0]
        with torch.no_grad():
            for name, p in model.hf_model.named_parameters():
                if '.adapter_c.' in name or '.adapter_s_hat.' in name:
                    p.fill_(float('nan'))
        batch = (torch.randn(2, 4), torch.tensor([0, 1]))
        with patch('alg.feddat_vlm.eval_vlm', side_effect=lambda m, *a, **kw: m.forward_feddat_logits(batch)):
            logits, _ = alg.server_eval([])
        self.assertTrue(torch.isfinite(logits).all())

    def test_optimizer_round_reset_and_exact_resume_including_personal_teacher(self):
        torch.manual_seed(23)
        alg = make_algorithm()
        batch = (torch.randn(2, 4), [], torch.tensor([1, 6]))
        for cid in (0, 1):
            alg.client_train(cid, [batch, batch], 0)
        self.assertEqual({s['step'].item() for s in alg.client_opt_states[0]['state'].values()}, {2, 4})
        self.assertEqual(alg.client_scheduler_states[0]['last_epoch'], 4)
        with self.assertRaises(ValueError):
            alg.client_train(0, [batch], 0)
        hats = alg.frozen_state_dict()
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'dat.pth')
            extra = {'completed_round': 1, 'efficiency': alg.efficiency_state_dict()}
            save_vlm_checkpoint(alg, path, extra)
            save_vlm_checkpoint(alg, _last_ckpt(path), extra)
            rng = torch.get_rng_state().clone()
            shared_before = copy.deepcopy(alg.server_adapter)
            for cid in (0, 1):
                alg.client_train(cid, [batch], 1)
                self.assertEqual({s['step'].item() for s in alg.client_opt_states[cid]['state'].values()}, {1, 2})
                self.assertEqual(alg.client_scheduler_states[cid]['last_epoch'], 2)
                for key, hat in alg.client_frozen_adapters[cid].items():
                    torch.testing.assert_close(hat, shared_before[key.replace('.adapter_s_hat.', '.adapter_s.')])
            alg.server_aggre()
            resumed = make_algorithm()
            resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
            self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            for cid in (0, 1):
                for key, value in hats[cid].items():
                    torch.testing.assert_close(resumed.client_frozen_adapters[cid][key], value, rtol=0, atol=0)
                resumed.client_train(cid, [batch], 1)
            resumed.server_aggre()
            for cid in (0, 1):
                for key, value in alg.client_adapters[cid].items():
                    torch.testing.assert_close(resumed.client_adapters[cid][key], value, rtol=0, atol=0)
            self.assertEqual(resumed.efficiency_state_dict(), alg.efficiency_state_dict())
            # Best-checkpoint evaluation also restores hats, without loading optimizers.
            load_vlm_checkpoint(resumed, path)
            for cid in (0, 1):
                for key, value in hats[cid].items():
                    torch.testing.assert_close(resumed.client_frozen_adapters[cid][key], value, rtol=0, atol=0)
            old = torch.load(path, weights_only=False)
            old.pop('feddat_frozen_adapters')
            torch.save(old, path)
            with self.assertRaisesRegex(ValueError, 'frozen teacher'):
                load_vlm_checkpoint(resumed, path)
            resumed.args.dat_temperature = 2
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                load_vlm_resume(resumed, path)

    def test_cli_defaults_recipe_and_invalid_inputs(self):
        args = cli_args(['--alg', 'feddat_vlm'])
        self.assertEqual((args.lr, args.weight_decay, args.warmup_ratio), (1e-4, .01, .1))
        self.assertEqual((args.dat_alpha, args.dat_beta, args.dat_temperature, args.dat_schedule_epochs), (1., 1., 3., 15))
        self.assertEqual((args.adapter_size, args.dat_reduction_factor), (None, 16))
        self.assertEqual(feddat_config(args)['betas'], [.9, .98])
        before = _fingerprint(args)
        args.dat_temperature = 2
        self.assertNotEqual(before, _fingerprint(args))
        self.assertEqual(cli_args(['--alg', 'c2a_vlm']).adapter_size, 16)
        other = cli_args(['--alg', 'trip_vlm'])
        self.assertEqual((other.dat_alpha, other.dat_beta), (.5, .5))
        for flag, value in [('dat_reduction_factor', '0'), ('dat_temperature', 'nan'),
                            ('dat_alpha', '-1'), ('adapter_size', '0'), ('dat_schedule_epochs', '0'),
                            ('local_epochs', '2'), ('warmup_ratio', '1')]:
            with self.subTest(flag=flag), patch('sys.stderr'), self.assertRaises(SystemExit):
                cli_args(['--alg', 'feddat_vlm', '--' + flag, value])


if __name__ == '__main__':
    unittest.main()
