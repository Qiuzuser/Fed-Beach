"""FedSDAF source numerics, private isolation, control accounting and resume."""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from alg.fedsdaf_vlm import fedsdaf_vlm, ScaffoldSGD, fedsdaf_config, train_fedsdaf_vlm
from network.fedsdaf_vlm import is_shared, is_private, start_round, set_phase, stage_objective
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.evalandprint_vlm import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_resume, load_vlm_checkpoint


class TinySDAF(llava_med.LLaVAMedModel):
    def __init__(self, dtype=torch.float32):
        nn.Module.__init__(self)
        self.mode = 'fedsdaf'
        self.hf_model = DummyHFModel()
        self.hf_model.config = self.hf_model.model.config = SimpleNamespace(hidden_size=4)
        self.hf_model.lm_head = nn.Linear(4, 7)
        for layer in self.hf_model.model.layers:
            layer.mlp = nn.Linear(4, 4)
        self.hf_model.to(dtype)
        self._apply_mode('fedsdaf', 8, 16., adapter_size=2)

    def prepare_feddat_batch(self, images, questions, answers):
        return images, answers

    def forward_feddat_logits(self, batch):
        images, targets = batch
        hidden = self.hf_model.model.mm_projector(images)
        for layer in self.hf_model.model.layers:
            hidden = hidden + layer.mlp(hidden)
        return self.hf_model.lm_head(hidden), targets


def make_algorithm(dtype=torch.float32):
    alg = fedsdaf_vlm.__new__(fedsdaf_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'fedsdaf_vlm'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    model = TinySDAF(dtype)
    alg.gpu_models = {0: model}
    opt = alg._make_optimizer([p for p in model.parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    state = model.trainable_state_dict()
    alg.server_adapter = copy.deepcopy(state)
    alg.client_adapters = [copy.deepcopy(state) for _ in range(2)]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete = True
    alg.early_stop_ref = .5
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    alg._init_runtime()
    return alg


class FedSDAFTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_scope_dual_formula_and_constructor_replicas(self):
        model = TinySDAF()
        expected = {n for n, p in model.named_parameters() if is_shared(n) or is_private(n)}
        self.assertEqual(expected, {n for n, p in model.named_parameters() if p.requires_grad})
        for layer in model.hf_model.model.layers:
            block = layer.mlp
            x = torch.randn(3, 4)
            h = block.mlp(x)
            shared = block.sdaf_invariant.up(F.gelu(block.sdaf_invariant.down(h)))
            private = block.sdaf_aware.up(F.gelu(block.sdaf_aware.down(h)))
            set_phase(model.hf_model.model, 'global')
            torch.testing.assert_close(block(x), block.sdaf_norm(h + shared))
            set_phase(model.hf_model.model, 'personal')
            torch.testing.assert_close(block(x), block.sdaf_private_norm(h + .5 * (shared + private)))
        state = model.trainable_state_dict()
        with self.assertRaises(ValueError):
            model.load_fedsdaf_state({})
        with self.assertRaises(ValueError):
            model.load_fedsdaf_state(state, global_only=True)
        args = cli_args(['--alg', 'fedsdaf_vlm'])
        args.n_clients, args.train_sample_counts = 2, [1, 3]
        previous = sys.modules.get('network.llava_med')
        sys.modules['network.llava_med'] = llava_med
        try:
            with patch.object(llava_med, 'build_llava_med', side_effect=lambda *a, **kw: TinySDAF()), \
                    patch('torch.cuda.device_count', return_value=2):
                alg = fedsdaf_vlm(args)
        finally:
            if previous is None:
                del sys.modules['network.llava_med']
            else:
                sys.modules['network.llava_med'] = previous
        for replica in alg.gpu_models.values():
            start_round(replica.hf_model.model)
            for key, value in replica.trainable_state_dict().items():
                torch.testing.assert_close(value, alg.client_adapters[0][key], rtol=0, atol=0)
            for layer in replica.hf_model.model.layers:
                for p, hat in zip(layer.mlp.sdaf_invariant.parameters(), layer.mlp.sdaf_hat.parameters()):
                    torch.testing.assert_close(p, hat, rtol=0, atol=0)
                    self.assertFalse(hat.requires_grad)

    def test_four_forwards_two_updates_use_updated_teacher_and_frozen_backbone(self):
        alg = make_algorithm()
        model, opt = alg.gpu_models[0], alg.gpu_optimizers[0]
        start_round(model.hf_model.model)
        named = dict(model.hf_model.named_parameters())
        before = {n: p.detach().clone() for n, p in named.items()}
        batch = (torch.randn(3, 4), [], torch.tensor([1, 2, 6]))
        forwards, gradients, teachers = [], [], []
        forward, step = model.forward_feddat_logits, opt.step
        def observed_forward(batch):
            logits, targets = forward(batch)
            forwards.append((model.hf_model.model.layers[0].mlp.phase, torch.is_grad_enabled(), logits.detach().clone()))
            return logits, targets
        def observed_step(*args, **kw):
            gradients.append({n for n, p in named.items() if p.grad is not None})
            return step(*args, **kw)
        def observed_objective(student, targets, teacher):
            teachers.append(teacher.detach().clone())
            return stage_objective(student, targets, teacher)
        with patch.object(model, 'forward_feddat_logits', side_effect=observed_forward), \
                patch.object(opt, 'step', side_effect=observed_step), \
                patch('alg.fedsdaf_vlm.stage_objective', side_effect=observed_objective):
            parts = train_fedsdaf_vlm(model, [batch], opt, [None] * len(opt.param_groups[0]['params']))
        self.assertEqual([(p, g) for p, g, _ in forwards],
                         [('dual', False), ('global', True), ('global', False), ('dual', True)])
        self.assertEqual(gradients, [{n for n in named if is_shared(n)}, {n for n in named if is_private(n)}])
        torch.testing.assert_close(teachers[0], forwards[0][2], rtol=0, atol=0)
        torch.testing.assert_close(teachers[1], forwards[2][2], rtol=0, atol=0)
        self.assertFalse(torch.equal(teachers[1], forwards[1][2]))
        for n, p in named.items():
            if not is_shared(n) and not is_private(n):
                torch.testing.assert_close(p, before[n], rtol=0, atol=0)
        self.assertAlmostEqual(parts['total_loss'], parts['shared_loss'] + parts['personal_loss'], places=6)

    def test_kl_numeric_and_gradient_match_source(self):
        student = torch.randn(5, 7, requires_grad=True)
        teacher = torch.randn(5, 7, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 3, 4])
        loss, ce, kl = stage_objective(student, targets, teacher)
        reference = F.cross_entropy(student, targets) + F.kl_div(
            F.log_softmax(student, dim=1), F.softmax(teacher.detach(), dim=1), reduction='batchmean')
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, student, retain_graph=True)[0],
                                   torch.autograd.grad(reference, student)[0])
        self.assertIsNone(torch.autograd.grad(loss, teacher, allow_unused=True)[0])

    def test_scaffold_step_matches_source_and_bf16_momentum_survives_reload(self):
        path = Path('/data/zlh/code/VLM/FedSDAF/network/FedOptimizer/Scaffold.py')
        if not path.exists():
            self.skipTest('official reference checkout unavailable')
        spec = importlib.util.spec_from_file_location('_reference_scaffold', path)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        ours, ref = nn.Parameter(torch.randn(7)), nn.Parameter(torch.randn(7))
        ref.data.copy_(ours.data)
        opt = ScaffoldSGD([ours], lr=.001, momentum=.9, weight_decay=.0005)
        official = source.Scaffold([ref], lr=.001, momentum=.9, weight_decay=.0005)
        for _ in range(3):
            grad, control = torch.randn(7), torch.randn(7)
            ours.grad, ref.grad = grad.clone(), grad.clone()
            opt.step([control])
            official.step([control])
            torch.testing.assert_close(ours, ref, rtol=0, atol=0)
        saved = copy.deepcopy(opt.state_dict())
        ours.data = ours.data.bfloat16()
        opt.load_state_dict(saved)
        torch.testing.assert_close(opt.state[ours]['momentum_buffer'], saved['state'][0]['momentum_buffer'], rtol=0, atol=0)
        self.assertEqual(opt.state[ours]['momentum_buffer'].dtype, torch.float32)

    def test_weighted_aggregation_preserves_private_and_counts_control_payload(self):
        alg = make_algorithm(torch.bfloat16)
        for cid, state in enumerate(alg.client_adapters):
            for key, value in state.items():
                value.fill_(2 + 4 * cid if is_shared(key) else 20 + cid)
            for value in alg.client_controls[cid].values():
                value.fill_(4 + cid)
        with self.assertRaises(RuntimeError):
            alg.server_aggre()
        alg.client_round = [0, 0]
        alg.server_aggre()
        for key, value in alg.server_adapter.items():
            torch.testing.assert_close(value, torch.full_like(value, 5.))
            torch.testing.assert_close(alg.server_control[key], torch.full_like(value, 4.75, dtype=torch.float32))
        for cid, state in enumerate(alg.client_adapters):
            for key, value in state.items():
                expected = 20 + cid if '.sdaf_aware.' in key else 5
                torch.testing.assert_close(value, torch.full_like(value, expected))
        shared, private = alg.global_private_parameter_counts()
        self.assertGreater(private, 0)
        self.assertEqual(alg.communication_upload_bytes(0), shared * (2 + 4))
        self.assertEqual(alg.communication_download_bytes(0), shared * (2 + 4))
        model = alg.gpu_models[0]
        with torch.no_grad():
            for n, p in model.hf_model.named_parameters():
                if is_private(n) or '.sdaf_hat.' in n:
                    p.fill_(float('nan'))
        batch = (torch.randn(2, 4).bfloat16(), torch.tensor([1, 2]))
        def evaluate(m, *a, **kw):
            self.assertEqual(kw['max_new_tokens'], alg.args.max_new_tokens)
            set_phase(m.hf_model.model, m._sdaf_infer_mode)
            return m.forward_feddat_logits(batch)
        with patch('alg.fedsdaf_vlm.eval_vlm', side_effect=evaluate):
            self.assertTrue(torch.isfinite(alg.server_eval([])[0]).all())
            self.assertTrue(torch.isfinite(alg.client_eval(0, [])[0]).all())
        self.assertEqual(model._sdaf_infer_mode, 'global')

    def test_controls_nonzero_persistent_optimizers_and_exact_resume(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(61)
                alg = make_algorithm(dtype)
                batch = (torch.randn(3, 4).to(dtype), [], torch.tensor([1, 2, 6]))
                initial = copy.deepcopy(alg.server_adapter)
                for cid in (0, 1):
                    alg.client_train(cid, [batch, batch], 0)
                    for key, control in alg.client_controls[cid].items():
                        expected = (initial[key].float() - alg.client_adapters[cid][key].float()) / .002
                        torch.testing.assert_close(control, expected, rtol=0, atol=0)
                self.assertTrue(any(c.abs().sum() > 0 for c in alg.client_controls[0].values()))
                with self.assertRaises(ValueError):
                    alg.client_train(0, [batch], 0)
                alg.server_aggre()
                self.assertEqual(alg.client_scheduler_states[0]['last_epoch'], 1)
                with tempfile.TemporaryDirectory() as tmp:
                    path = str(Path(tmp) / 'sdaf.pth')
                    extra = {'completed_round': 1, 'efficiency': alg.efficiency_state_dict()}
                    save_vlm_checkpoint(alg, path, extra)
                    save_vlm_checkpoint(alg, _last_ckpt(path), extra)
                    rng = torch.get_rng_state().clone()
                    for cid in (0, 1):
                        alg.client_train(cid, [batch], 1)
                    alg.server_aggre()
                    resumed = make_algorithm(dtype)
                    # Both fixtures must have the same frozen pretrained weights.
                    resumed.gpu_models[0].hf_model.load_state_dict(alg.gpu_models[0].hf_model.state_dict())
                    self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
                    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
                    for cid in (0, 1):
                        resumed.client_train(cid, [batch], 1)
                    resumed.server_aggre()
                    for cid in (0, 1):
                        for key, value in alg.client_adapters[cid].items():
                            torch.testing.assert_close(resumed.client_adapters[cid][key], value, rtol=0, atol=0)
                        for key, value in alg.client_controls[cid].items():
                            torch.testing.assert_close(resumed.client_controls[cid][key], value, rtol=0, atol=0)
                    self.assertEqual(resumed.efficiency_state_dict(), alg.efficiency_state_dict())
                    load_vlm_checkpoint(resumed, path)
                    broken = resumed.training_state_dict()
                    broken['server_control'] = {}
                    with self.assertRaises(ValueError):
                        resumed.validate_training_state(broken)
                    resumed.args.iters += 1
                    with self.assertRaises(ValueError):
                        load_vlm_resume(resumed, path)

    def test_cli_recipe_and_step_schedule(self):
        args = cli_args(['--alg', 'fedsdaf_vlm'])
        self.assertEqual((args.lr, args.weight_decay, args.warmup_ratio, args.adapter_size), (.001, .0005, 0, None))
        self.assertEqual(fedsdaf_config(args)['momentum'], .9)
        before = _fingerprint(args)
        args.iters += 1
        self.assertNotEqual(before, _fingerprint(args))
        for flag, value in [('adapter_size', '0'), ('lr', 'nan'), ('weight_decay', '-1'),
                            ('local_epochs', '2'), ('warmup_ratio', '.1')]:
            with self.subTest(flag=flag), patch('sys.stderr'), self.assertRaises(SystemExit):
                cli_args(['--alg', 'fedsdaf_vlm', '--' + flag, value])
        alg = make_algorithm()
        opt = alg.gpu_optimizers[0]
        scheduler = alg._scheduler(0, opt)
        for epoch in range(200):
            self.assertEqual(opt.param_groups[0]['lr'], .001)
            opt.step()
            scheduler.step()
        self.assertAlmostEqual(opt.param_groups[0]['lr'], .0001)


if __name__ == '__main__':
    unittest.main()
