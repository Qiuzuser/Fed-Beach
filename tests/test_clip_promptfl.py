"""Prompt-only training, per-client epoch schedules and label-space isolation."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.promptfl import _prompt_communication, promptfl
from main_leave_one_out import parse_args
from network.CLIP.models import BiomedCLIPPromptClassifier
from tests.test_clip_efficiency import _FakePooler
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import _experiment_fingerprint, _server_eval_for_client, load_resume, save_last_checkpoint
from util.clip.model_selection import _set_label_space


class TinyTokenizer:
    def __call__(self, texts):
        rows = []
        for text in texts:
            tokens = [1] + [3 + sum(map(ord, word)) % 60
                            for word in text.replace('.', ' .').split()] + [2]
            rows.append((tokens + [0] * 64)[:64])
        return torch.tensor(rows)


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(64, 4)
        self.mix = nn.Linear(4, 4)
        self.dropout = nn.Dropout(.9)

    def forward(self, inputs_embeds=None, attention_mask=None):
        return self.dropout(torch.tanh(self.mix(inputs_embeds)))


def make_model(labels=('alpha', 'beta', 'gamma'), ctx_init=None):
    clip = nn.Module()
    clip.visual = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.9))
    clip.text = nn.Module()
    clip.text.transformer = TinyText()
    clip.text.pooler = _FakePooler()
    clip.text.proj = nn.Linear(4, 4)
    clip.text.config = SimpleNamespace(pad_token_id=0)
    clip.logit_scale = nn.Parameter(torch.tensor(.7))
    with patch('network.CLIP.models.open_clip.create_model_and_transforms', return_value=(clip, None, None)), \
            patch('network.CLIP.models.open_clip.get_tokenizer', return_value=TinyTokenizer()):
        return BiomedCLIPPromptClassifier(len(labels), n_ctx=2, label_names=labels, ctx_init=ctx_init)


class CLIPPromptFLTests(unittest.TestCase):
    def algorithm_and_loaders(self):
        args = parse_args(['--alg', 'promptfl', '--device', 'cpu', '--iters', '3', '--n_ctx', '2'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        server = make_model()
        with patch('alg.CLIP.promptfl.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = promptfl(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 3),
                              batch_size=2) for n in (4, 12)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_only_input_context_has_gradients_and_frozen_backbone_is_deterministic(self):
        torch.manual_seed(9)
        model = make_model()
        self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad], ['ctx'])
        model.train()
        self.assertTrue(model.training)
        self.assertFalse(model.visual.training)
        self.assertFalse(model.text_transformer.training)
        x = torch.randn(3, 4)
        output = model(x)
        torch.testing.assert_close(output, model(x), rtol=0, atol=0)
        nn.functional.cross_entropy(output, torch.tensor([0, 1, 2])).backward()
        self.assertGreater(model.ctx.grad.count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if n != 'ctx'))
        prompts = model._build_prompts()
        torch.testing.assert_close(prompts[:, 1:3], model.ctx.expand(3, -1, -1))
        torch.testing.assert_close(prompts[:, :1], model.token_prefix)
        torch.testing.assert_close(prompts[:, 3:], model.token_suffix)
        self.assertNotIn('logit_scale', dict(model.named_parameters()))
        initialized = make_model(ctx_init='a_red_lesion')
        self.assertEqual(initialized.n_ctx, 3)

    def test_client_label_space_and_server_restore_keep_same_context(self):
        model = make_model()
        ctx = model.ctx
        _set_label_space(model, ['gamma', 'alpha'], 'cpu')
        self.assertIs(model.ctx, ctx)
        self.assertEqual(model.label_names, ('gamma', 'alpha'))
        self.assertEqual(model(torch.randn(1, 4)).shape, (1, 2))
        old_tokens = model.tokenized_prompts.clone()
        args = SimpleNamespace(client_label_names=[['beta']], device='cpu')
        observed = []

        def evaluate(_):
            observed.append(model.label_names)
            return (0., .5)

        alg = SimpleNamespace(server_model=model, server_eval=evaluate)
        with patch('util.clip.model_selection._build_text_features', side_effect=AssertionError('must use learned prompt')):
            _server_eval_for_client(args, alg, None, 0)
            self.assertEqual(observed, [('beta',)])
            with patch.object(alg, 'server_eval', side_effect=RuntimeError('evaluation failed')):
                with self.assertRaises(RuntimeError):
                    _server_eval_for_client(args, alg, None, 0)
        self.assertEqual(model.label_names, ('gamma', 'alpha'))
        self.assertIs(model.ctx, ctx)
        torch.testing.assert_close(model.tokenized_prompts, old_tokens, rtol=0, atol=0)

    def test_equal_client_ctx_aggregation_excludes_nan_and_preserves_class_buffers(self):
        algorithm, _ = self.algorithm_and_loaders()
        self.assertEqual(algorithm.train_sample_counts, [4, 12, 0])
        self.assertEqual(algorithm.client_weight, [.5, .5, 0.])
        _set_label_space(algorithm.client_model[0], ['gamma', 'alpha'], 'cpu')
        _set_label_space(algorithm.client_model[1], ['beta'], 'cpu')
        buffers = [model.tokenized_prompts.clone() for model in algorithm.client_model]
        with torch.no_grad():
            for model, value in zip(algorithm.client_model, (2., 6., float('nan'))):
                model.ctx.fill_(value)
        algorithm.server_aggre()
        torch.testing.assert_close(algorithm.server_model.ctx, torch.full((2, 4), 4.))
        for cid in (0, 1):
            torch.testing.assert_close(algorithm.client_model[cid].ctx, algorithm.server_model.ctx)
        self.assertTrue(torch.isnan(algorithm.client_model[2].ctx).all())
        for model, tokens in zip(algorithm.client_model, buffers):
            torch.testing.assert_close(model.tokenized_prompts, tokens, rtol=0, atol=0)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        snapshot = tracker.snapshot()['overall']
        self.assertEqual(snapshot['cumulative_upload_bytes'], 2 * 2 * 4 * 4)
        self.assertEqual(snapshot['cumulative_download_bytes'], 2 * 2 * 4 * 4)
        with self.assertRaises(ValueError):
            _prompt_communication(algorithm.server_model, algorithm.client_model, [.25, .75, 0.])

    def test_sgd_epoch_schedule_and_resume_match_continuous_training(self):
        torch.manual_seed(12)
        algorithm, loaders = self.algorithm_and_loaders()
        optimizer = algorithm.optimizers[0]
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.defaults['momentum'], .9)
        self.assertEqual(optimizer.defaults['weight_decay'], 5e-4)
        self.assertEqual(optimizer.param_groups[0]['lr'], 1e-5)
        self.assertIsNone(algorithm.schedulers[2])
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
            self.assertEqual(algorithm.schedulers[cid].last_epoch, 1)
            self.assertEqual(algorithm.optimizers[cid].param_groups[0]['lr'], .001)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'prompt.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            for cid in (0, 1):
                algorithm.client_train(cid, loaders[cid], 1)
            algorithm.server_aggre()
            expected = copy.deepcopy(algorithm.server_model.state_dict())
            restored, _ = self.algorithm_and_loaders()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            self.assertEqual(load_resume(restored, path, tracker=restored_tracker)['start_iter'], 1)
            for cid in (0, 1):
                restored.client_train(cid, loaders[cid], 1)
            restored.server_aggre()
        for key, value in restored.server_model.state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        self.assertAlmostEqual(restored.optimizers[0].param_groups[0]['lr'], .00075)
        for old, new in zip(algorithm.optimizers, restored.optimizers):
            for key, item in old.state_dict()['state'].items():
                torch.testing.assert_close(new.state_dict()['state'][key]['momentum_buffer'],
                                           item['momentum_buffer'], rtol=0, atol=0)
        changed = copy.deepcopy(restored.clip_checkpoint_state_dict())
        changed['schedulers'][0]['max_epochs'] += 1
        with self.assertRaises(ValueError):
            restored.validate_clip_checkpoint_state_dict(changed)

    def test_defaults_and_prompt_recipe_fingerprint(self):
        args = parse_args(['--alg', 'promptfl'])
        self.assertEqual(args.model, 'biomedclip_prompt')
        self.assertEqual((args.n_ctx, args.lr, args.weight_decay, args.prompt_warmup_lr),
                         (16, .001, .0005, 1e-5))
        fingerprint = _experiment_fingerprint(args)
        args.prompt_warmup_lr = 2e-5
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)


if __name__ == '__main__':
    unittest.main()
