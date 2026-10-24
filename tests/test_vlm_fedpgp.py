"""FedPGP-LLaVA decomposition, official contrast/SGD and private FL state."""
import ast
import copy
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from alg.VLM.fedpgp_vlm import fedpgp_vlm, SHARED_KEY, PRIVATE_KEYS, fedpgp_config
from network.VLM.fedpgp_vlm import contrastive_loss, insert_after_image
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.vlm.evaluation import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_resume


class TinyPGP(llava_med.LLaVAMedModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.mode, self.n_prompt, self.fedpgp_rank = 'fedpgp', 16, 4
        self.hf_model = DummyHFModel()
        self.hf_model.config = SimpleNamespace(hidden_size=4)
        self._apply_mode('fedpgp', 8, 16.)

    def forward_fedpgp_objective(self, images, questions, answers, device, mu, temperature):
        layer = self.hf_model.model.mm_projector
        global_feature = layer(images + self.fedpgp_prompt(True).mean(0))
        personal_feature = layer(images + self.fedpgp_prompt(False).mean(0))
        task = (personal_feature - answers).square().mean()
        contrast = contrastive_loss(layer(images), global_feature, personal_feature, temperature)
        return dict(task_loss=task, contrastive_loss=contrast,
                    weighted_regularization=mu * contrast, total_loss=task + mu * contrast)


def make_algorithm():
    alg = fedpgp_vlm.__new__(fedpgp_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'fedpgp_vlm'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 3]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyPGP()}
    opt = alg._make_optimizer([p for p in alg.gpu_models[0].parameters() if p.requires_grad])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None] * 2
    state = alg.gpu_models[0].trainable_state_dict()
    alg.server_adapter = {SHARED_KEY: state[SHARED_KEY].clone()}
    alg.client_adapters = [copy.deepcopy(state) for _ in range(2)]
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


class FedPGPTests(unittest.TestCase):
    def test_prompt_scope_initialization_and_decomposition(self):
        model = TinyPGP()
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(set(params), PRIVATE_KEYS | {SHARED_KEY})
        prompt = model.fedpgp_prompt
        torch.manual_seed(67)
        expected = [torch.empty_like(v).normal_(std=.02) for v in (prompt.U, prompt.V, prompt.sigma)]
        torch.manual_seed(67)
        model._apply_mode('fedpgp', 8, 16.)
        prompt = model.fedpgp_prompt
        for actual, reference in zip((prompt.U, prompt.V, prompt.sigma), expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(prompt(), prompt.sigma + prompt.U @ prompt.V)
        torch.testing.assert_close(prompt(True), prompt.sigma)
        snapshot = model.trainable_state_dict()
        snapshot[SHARED_KEY].zero_()
        self.assertFalse(torch.equal(prompt.sigma, snapshot[SHARED_KEY]))
        for bad in ({SHARED_KEY: prompt.sigma.detach()}, {**snapshot, 'mm_projector': torch.zeros(1)}):
            with self.assertRaises(ValueError):
                model.load_trainable_state_dict(bad)

    def test_insert_after_expanded_image_with_unequal_lengths(self):
        prompt = torch.randn(3, 4, requires_grad=True)
        ids = torch.tensor([[1, -200, 2, 3], [1, 5, -200, 0]])
        old_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
        embeds = torch.randn(2, 7, 4, dtype=torch.bfloat16)
        mask = torch.tensor([[1] * 7, [1] * 6 + [0]])
        labels = torch.tensor([[-100] * 5 + [2, 3], [-100] * 7])
        out, new_mask, targets = insert_after_image(prompt, ids, old_mask, embeds, mask, labels)
        # Four image patches: image at 1 -> insert at 5; image at 2 -> insert at 6.
        for row, cut in enumerate((5, 6)):
            torch.testing.assert_close(out[row, :cut], embeds[row, :cut])
            torch.testing.assert_close(out[row, cut:cut + 3], prompt.bfloat16())
            torch.testing.assert_close(out[row, cut + 3:], embeds[row, cut:])
            self.assertTrue((targets[row, cut:cut + 3] == -100).all())
        self.assertEqual(new_mask.sum(1).tolist(), [10, 9])
        out.float().sum().backward()
        torch.testing.assert_close(prompt.grad, torch.full_like(prompt, 2.))
        with self.assertRaises(ValueError):
            insert_after_image(prompt, ids.clamp_min(0), old_mask, embeds, mask, labels)

    def test_contrastive_formula_and_gradient_match_official_code(self):
        path = Path('/data/zlh/code/CLIP/FedPGP/trainers/fedpgp.py')
        if not path.exists():
            self.skipTest('optional official reference checkout unavailable')
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FedPGP')
        forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_backward')
        branch = next(n for n in forward.body if isinstance(n, ast.If)).orelse
        # Execute the actual published positive/negative logits and loss2 statements.
        start = next(i for i, n in enumerate(branch) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'posi')
        end = next(i for i, n in enumerate(branch) if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'loss2')
        values = [torch.randn(5, 7, requires_grad=True) for _ in range(3)]
        anchor, shared, personal = values
        env = dict(torch=torch, F=F, cos=nn.CosineSimilarity(dim=-1),
                   self=SimpleNamespace(temp=.5, device='cpu'), text_features_0=anchor.detach(),
                   text_features_sigma=shared, text_features=personal)
        exec(compile(ast.Module(body=branch[start:end + 1], type_ignores=[]), str(path), 'exec'), env)
        actual = contrastive_loss(anchor, shared, personal)
        torch.testing.assert_close(actual, env['loss2'])
        grads = torch.autograd.grad(actual, values, allow_unused=True)
        reference = torch.autograd.grad(env['loss2'], (shared, personal))
        self.assertIsNone(grads[0])
        for a, b in zip(grads[1:], reference):
            torch.testing.assert_close(a, b)

    def test_sample_weighted_sigma_and_private_factors_survive_broadcast(self):
        alg = make_algorithm()
        for cid, state in enumerate(alg.client_adapters):
            state[SHARED_KEY].fill_(2. + 4. * cid)
            for key in PRIVATE_KEYS:
                state[key].fill_(10. + cid)
        private = [{k: v.clone() for k, v in state.items() if k in PRIVATE_KEYS}
                   for state in alg.client_adapters]
        alg.server_aggre()
        self.assertEqual(set(alg.server_adapter), {SHARED_KEY})
        torch.testing.assert_close(alg.server_adapter[SHARED_KEY], torch.full((16, 4), 5.))
        for cid, state in enumerate(alg.client_adapters):
            torch.testing.assert_close(state[SHARED_KEY], alg.server_adapter[SHARED_KEY])
            for key in PRIVATE_KEYS:
                torch.testing.assert_close(state[key], private[cid][key], rtol=0, atol=0)
        self.assertEqual(alg.global_private_parameter_counts(), (64, 80))
        self.assertEqual(alg.communication_upload_bytes(0), 64 * 4)
        self.assertEqual(alg.communication_download_bytes(0), 64 * 4)

    def test_server_uses_only_sigma_and_client_recovers_own_factors(self):
        alg = make_algorithm()
        model = alg.gpu_models[0]
        original = copy.deepcopy(alg.client_adapters)
        with torch.no_grad():
            model.fedpgp_prompt.U.fill_(float('nan'))
            model.fedpgp_prompt.V.fill_(float('nan'))
        def evaluate(model, *args, **kwargs):
            self.assertTrue(model._fedpgp_global)
            self.assertTrue(torch.isfinite(model.fedpgp_prompt(True)).all())
            return 0., .5
        with patch('alg.VLM.fedpgp_vlm.eval_vlm', side_effect=evaluate):
            self.assertEqual(alg.server_eval([]), (0., .5))
        self.assertFalse(model._fedpgp_global)
        alg._load_client_to_gpu(1, 0)
        self.assertFalse(model._fedpgp_global)
        for cid, state in enumerate(alg.client_adapters):
            for key in state:
                torch.testing.assert_close(state[key], original[cid][key], rtol=0, atol=0)
        with patch('alg.VLM.fedpgp_vlm.eval_vlm', side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):
                alg.server_eval([])
        self.assertFalse(model._fedpgp_global)

    def test_sgd_client_isolation_and_resumable_private_states(self):
        torch.manual_seed(19)
        alg = make_algorithm()
        batch = (torch.randn(2, 4), [], torch.randn(2, 4))
        for cid in (0, 1):
            alg.client_train(cid, [batch, batch], 0)
        for key in alg.client_adapters[0]:
            torch.testing.assert_close(alg.client_adapters[0][key], alg.client_adapters[1][key], rtol=0, atol=0)
        opt = alg.gpu_optimizers[0]
        self.assertIsInstance(opt, torch.optim.SGD)
        self.assertEqual((opt.defaults['lr'], opt.defaults['momentum'], opt.defaults['weight_decay']),
                         (.001, .9, .0005))
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'pgp.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            for cid in (0, 1):
                alg.client_train(cid, [batch], 1)
            alg.server_aggre()
            resumed = make_algorithm()
            resumed.gpu_models[0].load_state_dict(alg.gpu_models[0].state_dict())
            self.assertEqual(load_vlm_resume(resumed, path)['start_iter'], 1)
            for cid in (0, 1):
                resumed.client_train(cid, [batch], 1)
            resumed.server_aggre()
            for cid in (0, 1):
                for key in alg.client_adapters[cid]:
                    torch.testing.assert_close(alg.client_adapters[cid][key],
                                               resumed.client_adapters[cid][key], rtol=0, atol=0)
                for key, history in alg.client_opt_states[cid]['state'].items():
                    torch.testing.assert_close(history['momentum_buffer'],
                        resumed.client_opt_states[cid]['state'][key]['momentum_buffer'], rtol=0, atol=0)
            self.assertEqual(alg.efficiency_state_dict(), resumed.efficiency_state_dict())
            self.assertEqual(alg.efficiency_state_dict()['evaluation_upload_bytes'], 0)
            resumed.args.fedpgp_rank += 1
            with self.assertRaises(ValueError):
                load_vlm_resume(resumed, path)

    def test_cli_recipe_defaults_and_fingerprint(self):
        args = cli_args(['--alg', 'fedpgp_vlm'])
        self.assertEqual((args.n_prompt, args.fedpgp_rank, args.fedpgp_mu, args.fedpgp_temp), (16, 4, 1., .5))
        self.assertEqual((args.lr, args.weight_decay, args.warmup_ratio), (.001, .0005, 0.))
        self.assertIn('mm_projector', ' '.join(fedpgp_config(args)['frozen']))
        before = _fingerprint(args)
        args.fedpgp_mu += .1
        self.assertNotEqual(_fingerprint(args), before)


if __name__ == '__main__':
    unittest.main()
