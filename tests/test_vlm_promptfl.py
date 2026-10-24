"""PromptFL-LLaVA recipe, input-only scope, federation and exact resume."""
import copy
import importlib.util
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from alg.VLM.promptfl_vlm import promptfl_vlm, promptfl_config
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from tests.test_vlm_fedsalora import cli_args
from util.vlm.evaluation import _fingerprint, _last_ckpt, save_vlm_checkpoint, load_vlm_resume


class TinyPrompt(llava_med.LLaVAMedModel):
    def __init__(self):
        nn.Module.__init__(self)
        self.hf_model = DummyHFModel()
        self.hf_model.config = SimpleNamespace(hidden_size=4)
        self.n_prompt, self.mode = 16, 'prompt'
        self._apply_mode('prompt', 8, 16.)

    def forward_loss(self, images, questions, answers, device):
        predicted = self.hf_model.model.mm_projector(images + self.prompt_embeddings.mean(0))
        return (predicted - answers).square().mean()


def make_algorithm():
    alg = promptfl_vlm.__new__(promptfl_vlm)
    nn.Module.__init__(alg)
    alg.args = cli_args(['--alg', 'promptfl_vlm', '--iters', '5'])
    alg.args.n_clients, alg.args.train_sample_counts = 2, [1, 9]
    alg.n_gpus = 1
    alg.gpu_models = {0: TinyPrompt()}
    opt = alg._make_optimizer([alg.gpu_models[0].prompt_embeddings])
    alg.gpu_optimizers = {0: opt}
    alg.client_opt_states = [copy.deepcopy(opt.state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None] * 2
    alg.server_adapter = alg.gpu_models[0].trainable_state_dict()
    alg.client_adapters = [copy.deepcopy(alg.server_adapter) for _ in range(2)]
    alg.gpu_locks = {0: threading.Lock()}
    alg._efficiency_lock = threading.Lock()
    alg._upload_bytes = alg._download_bytes = alg._evaluation_upload_bytes = 0
    alg._client_peak_memory_bytes = [0, 0]
    alg._efficiency_complete = True
    alg.early_stop_ref = .5
    alg._start_memory_tracking = lambda gid: []
    alg._finish_memory_tracking = lambda cid, devices: None
    return alg


class PromptFLVLMTests(unittest.TestCase):
    def test_only_prompt_trainable_and_normal_initialization(self):
        model = TinyPrompt()
        torch.manual_seed(73)
        expected = torch.empty(16, 4).normal_(std=.02)
        torch.manual_seed(73)
        model._apply_mode('prompt', 8, 16.)
        torch.testing.assert_close(model.prompt_embeddings, expected, rtol=0, atol=0)
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad],
                         ['prompt_embeddings'])
        self.assertEqual(model.prompt_embeddings.dtype, torch.float32)
        snapshot = model.trainable_state_dict()
        snapshot['prompt_embeddings'].zero_()
        torch.testing.assert_close(model.prompt_embeddings, expected, rtol=0, atol=0)
        for bad in ({}, {'unexpected': expected}, {'prompt_embeddings': expected[:2]}):
            with self.assertRaises(ValueError):
                model.load_trainable_state_dict(bad)

    def test_prompt_embedding_dtype_mask_labels_and_gradient(self):
        model = TinyPrompt()
        embeds = torch.randn(2, 5, 4, dtype=torch.bfloat16)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        labels = torch.tensor([[-100, -100, -100, 5, 6], [-100, -100, 7, -100, -100]])
        out, new_mask, new_labels = model._prepend_prompt(embeds, mask, labels)
        self.assertEqual(out.dtype, torch.bfloat16)
        torch.testing.assert_close(out[:, 16:], embeds)
        torch.testing.assert_close(out[:, :16], model.prompt_embeddings.bfloat16().expand(2, -1, -1))
        self.assertTrue((new_labels[:, :16] == -100).all())
        self.assertTrue((new_mask[:, :16] == 1).all())
        torch.testing.assert_close(new_mask[:, 16:], mask)
        torch.testing.assert_close(new_labels[:, 16:], labels)
        out.float().sum().backward()
        torch.testing.assert_close(model.prompt_embeddings.grad, torch.full((16, 4), 2.))

    def test_equal_aggregation_broadcast_and_prompt_only_communication(self):
        alg = make_algorithm()
        for cid, value in enumerate((2., 6.)):
            alg.client_adapters[cid]['prompt_embeddings'].fill_(value)
        alg.server_aggre()
        self.assertEqual(alg.client_weight, [.5, .5])  # Counts are deliberately unequal.
        for state in [alg.server_adapter, *alg.client_adapters]:
            self.assertEqual(set(state), {'prompt_embeddings'})
            torch.testing.assert_close(state['prompt_embeddings'], torch.full((16, 4), 4.))
        alg.client_adapters[0]['prompt_embeddings'].zero_()
        self.assertTrue((alg.server_adapter['prompt_embeddings'] == 4).all())
        self.assertEqual(alg.communication_upload_bytes(0), 16 * 4 * 4)
        self.assertEqual(alg.communication_download_bytes(0), 16 * 4 * 4)

    def test_defaults_and_incompatible_recipe_fingerprints(self):
        args = cli_args(['--alg', 'promptfl_vlm'])
        self.assertEqual((args.n_prompt, args.lr, args.weight_decay, args.prompt_warmup_lr),
                         (16, .001, .0005, 1e-5))
        self.assertEqual((args.batch, args.local_epochs, args.iters, args.warmup_ratio), (16, 1, 200, 0))
        self.assertEqual(promptfl_config(args)['optimizer'], 'torch.optim.SGD')
        before = _fingerprint(args)
        args.prompt_warmup_lr *= 2
        self.assertNotEqual(before, _fingerprint(args))
        before = _fingerprint(args)
        args.iters += 1
        self.assertNotEqual(before, _fingerprint(args))

    def test_epoch_schedule_matches_official_dassl_with_client_swapping(self):
        path = Path('/data/zlh/code/CLIP/PromptFL/Dassl/dassl/optim/lr_scheduler.py')
        if not path.is_file():
            self.skipTest('optional official PromptFL checkout unavailable')
        spec = importlib.util.spec_from_file_location('_official_promptfl_schedule', path)
        official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        for epochs in (5, 200):
            alg = make_algorithm()
            alg.args.iters = epochs
            p = nn.Parameter(torch.ones(1))
            opt = torch.optim.SGD([p], lr=.001, momentum=.9, weight_decay=5e-4)
            cfg = SimpleNamespace(LR_SCHEDULER='cosine', STEPSIZE=(-1,), GAMMA=.1,
                                  MAX_EPOCH=epochs, WARMUP_EPOCH=1, WARMUP_RECOUNT=True,
                                  WARMUP_TYPE='constant', WARMUP_CONS_LR=1e-5)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                reference = official.build_lr_scheduler(opt, cfg)
            for r in range(epochs):
                for cid in (0, 1):
                    alg._load_client_to_gpu(cid, 0)
                    current = alg.gpu_optimizers[0]
                    scheduler = alg._epoch_scheduler(cid, current, r)
                    self.assertAlmostEqual(current.param_groups[0]['lr'], opt.param_groups[0]['lr'], places=15)
                    current.step()
                    scheduler.step()
                    alg.client_scheduler_states[cid] = copy.deepcopy(scheduler.state_dict())
                    alg._save_client_from_gpu(cid, 0)
                opt.step()
                reference.step()

    def test_client_momentum_isolation_and_complete_resume(self):
        torch.manual_seed(37)
        alg = make_algorithm()
        batch = (torch.randn(2, 4), [], torch.randn(2, 4))
        loaders = [[batch, batch], [batch, batch]]
        initial = alg.gpu_models[0].prompt_embeddings.detach().clone()
        seen_lr = []
        handle = alg.gpu_optimizers[0].register_step_pre_hook(
            lambda opt, args, kwargs: seen_lr.append(opt.param_groups[0]['lr']))
        for cid in (0, 1):
            alg.client_train(cid, loaders[cid], 0)
            self.assertEqual(alg.client_scheduler_states[cid]['last_epoch'], 1)
        self.assertEqual(seen_lr, [1e-5] * 4)  # No per-batch scheduler stepping.
        handle.remove()
        torch.testing.assert_close(alg.client_adapters[0]['prompt_embeddings'],
                                   alg.client_adapters[1]['prompt_embeddings'], rtol=0, atol=0)
        self.assertFalse(torch.equal(initial, alg.client_adapters[0]['prompt_embeddings']))
        self.assertIsInstance(alg.gpu_optimizers[0], torch.optim.SGD)
        defaults = alg.gpu_optimizers[0].defaults
        self.assertEqual((defaults['momentum'], defaults['weight_decay'], defaults['dampening'],
                          defaults['nesterov']), (.9, .0005, 0, False))
        alg.server_aggre()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'prompt.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            for cid in (0, 1):
                alg.client_train(cid, loaders[cid], 1)
            alg.server_aggre()
            restored = make_algorithm()
            restored.gpu_models[0].load_state_dict(alg.gpu_models[0].state_dict())
            self.assertEqual(load_vlm_resume(restored, path)['start_iter'], 1)
            for cid in (0, 1):
                restored.client_train(cid, loaders[cid], 1)
            restored.server_aggre()
            torch.testing.assert_close(alg.server_adapter['prompt_embeddings'],
                                       restored.server_adapter['prompt_embeddings'], rtol=0, atol=0)
            for old, new in zip(alg.client_opt_states, restored.client_opt_states):
                for key, value in old['state'].items():
                    torch.testing.assert_close(value['momentum_buffer'],
                                               new['state'][key]['momentum_buffer'], rtol=0, atol=0)
            self.assertEqual(alg.client_scheduler_states, restored.client_scheduler_states)
            self.assertEqual(alg.efficiency_state_dict(), restored.efficiency_state_dict())
            checkpoint = torch.load(_last_ckpt(path), weights_only=False)
            checkpoint.pop('training_state')
            torch.save(checkpoint, _last_ckpt(path))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                load_vlm_resume(restored, path)


if __name__ == '__main__':
    unittest.main()
