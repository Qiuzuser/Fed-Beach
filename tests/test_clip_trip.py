"""TRIP routing, loss, expert isolation, federation, labels and round resume."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.tripclip import tripclip, trip_communication, trip_objective
from main_leave_one_out import parse_args
from network.CLIP.trip import BiomedCLIPTRIPClassifier, capacity_assignment, cluster_tokens, match_experts
from tests.test_clip_efficiency import _FakePooler
from tests.test_clip_promptfl import TinyText, TinyTokenizer
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import _experiment_fingerprint, _server_eval_for_client, load_resume, save_last_checkpoint
from util.clip.model_selection import _set_label_space


class TinyTrunk(nn.Module):
    embed_dim = 4

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(4, 4)
        self.patch_drop = nn.Dropout(.8)
        self.norm_pre = nn.LayerNorm(4)
        self.blocks = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Dropout(.8))
        self.norm = nn.LayerNorm(4)

    def _pos_embed(self, x):
        return torch.cat((x.mean(1, keepdim=True), x), dim=1)

    def forward_head(self, tokens):
        return tokens[:, 0]

    def forward(self, x):
        tokens = self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(x))))
        return self.forward_head(self.norm(self.blocks(tokens)))


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = TinyTrunk()
        self.head = nn.Linear(4, 4)

    def forward(self, x):
        return self.head(self.trunk(x))


def make_model(labels=('alpha', 'beta', 'gamma')):
    clip = nn.Module()
    clip.visual = TinyVisual()
    clip.text = nn.Module()
    clip.text.transformer = TinyText()
    clip.text.pooler = _FakePooler()
    clip.text.proj = nn.Linear(4, 4)
    clip.text.config = SimpleNamespace(pad_token_id=0)
    clip.logit_scale = nn.Parameter(torch.tensor(.7))
    with patch('network.CLIP.models.open_clip.create_model_and_transforms', return_value=(clip, None, None)), \
            patch('network.CLIP.models.open_clip.get_tokenizer', return_value=TinyTokenizer()):
        return BiomedCLIPTRIPClassifier(len(labels), labels, n_ctx=2, experts=2,
                                        seed=7, cluster_iters=5, text_chunk=2)


class TRIPTests(unittest.TestCase):
    def algorithm_and_loaders(self):
        args = parse_args(['--alg', 'tripclip', '--device', 'cpu', '--iters', '3',
                           '--trip_experts', '2', '--n_ctx', '2', '--trip_cluster_iters', '5'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        args.client_label_names = [['beta', 'alpha'], ['gamma', 'alpha', 'beta'], ['alpha']]
        server = make_model()
        clients = [copy.deepcopy(server) for _ in range(3)]
        for model, labels in zip(clients, args.client_label_names):
            _set_label_space(model, labels, 'cpu')
        with patch('alg.CLIP.tripclip.modelsel', return_value=(server, clients, [.5, .5, 0.])):
            algorithm = tripclip(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4, 4), torch.arange(n) % classes), batch_size=2)
                   for n, classes in ((2, 2), (6, 3))] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_capacity_drops_overflow_and_hungarian_assigns_distinct_experts(self):
        assignments = capacity_assignment(torch.tensor([[0., 10.], [1., 10.], [2., 10.], [9., 0.]]),
                                          torch.zeros(2), torch.tensor([1, 3]))
        self.assertEqual(assignments.tolist(), [0, -1, -1, 1])
        keys = torch.eye(3)
        centroids = keys[[2, 0, 1]]
        torch.testing.assert_close(match_experts(centroids, keys, torch.tensor([1., 3., 2.])),
                                   torch.tensor([.5, 1/3, 1/6]))
        tokens = torch.randn(19, 4)
        for capacity in (1., 2.):
            assignment, centers, counts, _ = cluster_tokens(tokens, 3, capacity, seed=13, max_iters=9)
            self.assertTrue((counts <= torch.tensor([int(6 * capacity) + 1, int(6 * capacity), int(6 * capacity)])).all())
            self.assertEqual(counts.sum().item(), (assignment >= 0).sum().item())
            self.assertTrue(torch.isfinite(centers).all())
            for a, b in zip(cluster_tokens(tokens, 3, capacity, seed=13, max_iters=9)[:3],
                            (assignment, centers, counts)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_router_is_image_local_repeatable_and_keys_are_frozen(self):
        model = make_model()
        model.eval()
        images = torch.randn(2, 4, 4)
        image_features, tokens = model.encode_image_tokens(images)
        torch.testing.assert_close(image_features, F.normalize(model.visual(images), dim=-1))
        self.assertEqual(tokens.shape, (2, 5, 4))  # includes CLS
        weights = model.route(tokens)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        torch.manual_seed(919)
        model._route_cache.clear()
        torch.testing.assert_close(model.route(tokens.flip(0)), weights.flip(0), rtol=0, atol=0)
        torch.testing.assert_close(model.route(tokens[:1]), weights[:1], rtol=0, atol=0)
        self.assertNotIn('route_keys', dict(model.named_parameters()))
        self.assertFalse(model.route_keys.requires_grad)
        torch.testing.assert_close(model.route_keys @ model.route_keys.T, torch.eye(2), atol=1e-6, rtol=1e-6)

    def test_soft_anchor_matches_official_formula_and_kl_gradient(self):
        logits = torch.randn(4, 3, requires_grad=True)
        teacher = torch.randn(4, 3, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 0])
        loss, ce, anchor = trip_objective(logits, teacher, labels, .8)
        probabilities = teacher.detach().softmax(-1)
        expected = F.cross_entropy(logits, labels) - .8 * (probabilities * logits.log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(loss, expected)
        kl = F.kl_div(logits.log_softmax(-1), probabilities, reduction='batchmean')
        torch.testing.assert_close(torch.autograd.grad(anchor, logits, retain_graph=True)[0],
                                   torch.autograd.grad(kl, logits, retain_graph=True)[0])
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(logits.grad.count_nonzero().item(), 0)

    def test_teacher_uses_single_dermoscopy_text_and_native_encoder(self):
        model = make_model()
        texts = ['This is a dermoscopic image of alpha.',
                 'This is a dermoscopic image of beta.',
                 'This is a dermoscopic image of gamma.']
        model._teacher_cache.clear()
        with patch.object(model, '_prompt_tokenizer', wraps=TinyTokenizer()) as tokenizer:
            model._refresh_teacher()
            model._refresh_teacher()
        tokenizer.assert_called_once_with(texts)
        ids = TinyTokenizer()(texts)
        mask = (ids != model.text_pad_id).long()
        with torch.no_grad():
            embeds = model.text_transformer.embeddings.word_embeddings(ids)
            encoded = model.text_transformer(inputs_embeds=embeds, attention_mask=mask)
            expected = F.normalize(model.text_proj(model.text_pooler(encoded, mask)), dim=-1)
        torch.testing.assert_close(model.teacher_features, expected)
        self.assertFalse(model.teacher_features.requires_grad)

    def test_only_independent_input_experts_receive_gradients(self):
        model = make_model()
        other = model.ctx[1].detach().clone()
        with torch.no_grad():
            model.ctx[0].add_(.3)
        torch.testing.assert_close(model.ctx[1], other, rtol=0, atol=0)
        self.assertEqual([name for name, p in model.named_parameters() if p.requires_grad], ['ctx'])
        model.train()
        for module in (model.visual, model.text_transformer, model.text_pooler, model.text_proj):
            self.assertTrue(all(not sub.training for sub in module.modules()))
        images = torch.randn(2, 4, 4)
        logits, teacher, weights = model(images, return_teacher=True)
        torch.testing.assert_close(logits, model(images), rtol=0, atol=0)
        self.assertFalse(teacher.requires_grad or weights.requires_grad)
        trip_objective(logits, teacher, torch.tensor([0, 1]))[0].backward()
        self.assertTrue(torch.isfinite(model.ctx.grad).all())
        self.assertGreater(model.ctx.grad.count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for name, p in model.named_parameters() if name != 'ctx'))

    def test_dynamic_context_is_mixed_before_encoding_and_padding_trim_is_equivalent(self):
        model = make_model()
        model.eval()
        weights = torch.tensor([[.25, .75]])
        contexts = (weights[:, :, None, None] * model.ctx[None]).sum(1)
        text = model._encode_contexts(contexts)[0]
        prompts = torch.cat((model.token_prefix, contexts.expand(3, -1, -1), model.token_suffix), dim=1)
        mask = (model.tokenized_prompts != model.text_pad_id).long()
        output = model.text_transformer(inputs_embeds=prompts, attention_mask=mask)
        full = F.normalize(model.text_proj(model.text_pooler(output, mask)), dim=-1)
        torch.testing.assert_close(text, full)

    def test_labels_update_prompts_and_teacher_then_restore_without_touching_experts(self):
        model = make_model()
        original = copy.deepcopy(model.state_dict())
        parameter = model.ctx
        args = SimpleNamespace(device='cpu', client_label_names=[['gamma', 'alpha'], ['beta']])
        shapes = []

        def evaluate(_):
            model.eval()
            output = model(torch.randn(1, 4, 4))
            shapes.append(output.shape[-1])
            self.assertEqual(model.teacher_features.shape[0], output.shape[-1])
            return 0., .5

        algorithm = SimpleNamespace(server_model=model, server_eval=evaluate)
        for cid in (0, 1):
            _server_eval_for_client(args, algorithm, None, cid)
        self.assertEqual(shapes, [2, 1])
        with patch.object(algorithm, 'server_eval', side_effect=RuntimeError('evaluation failed')):
            with self.assertRaises(RuntimeError):
                _server_eval_for_client(args, algorithm, None, 0)
        self.assertIs(model.ctx, parameter)
        self.assertEqual(model.label_names, ('alpha', 'beta', 'gamma'))
        for key, value in original.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)

    def test_sample_weighted_expert_aggregation_only_communicates_experts(self):
        algorithm, _ = self.algorithm_and_loaders()
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        with torch.no_grad():
            for model, value in zip(algorithm.client_model, (2., 6., float('nan'))):
                model.ctx[0].fill_(value)
                model.ctx[1].fill_(value + 100)
        before = [copy.deepcopy(model.state_dict()) for model in algorithm.client_model]
        trip_communication(algorithm.server_model, algorithm.client_model, algorithm.client_weight)
        torch.testing.assert_close(algorithm.server_model.ctx[0], torch.full((2, 4), 5.))
        torch.testing.assert_close(algorithm.server_model.ctx[1], torch.full((2, 4), 105.))
        self.assertTrue(torch.isnan(algorithm.client_model[2].ctx).all())
        for cid, model in enumerate(algorithm.client_model):
            for name, value in model.state_dict().items():
                if name != 'ctx':
                    torch.testing.assert_close(value, before[cid][name], rtol=0, atol=0)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        total = tracker.snapshot()['overall']
        self.assertEqual(total['cumulative_upload_bytes'], 2 * algorithm.server_model.ctx.numel() * 4)
        self.assertEqual(total['cumulative_download_bytes'], total['cumulative_upload_bytes'])
        algorithm.client_model[0].route_keys.add_(1)
        with self.assertRaises(ValueError):
            trip_communication(algorithm.server_model, algorithm.client_model, algorithm.client_weight)

    def test_official_optimizer_resets_per_round_and_resume_matches_continuation(self):
        torch.manual_seed(19)
        algorithm, loaders = self.algorithm_and_loaders()
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        optimizer = algorithm.optimizers[0]
        self.assertEqual(optimizer.defaults['betas'], (.9, .98))
        self.assertEqual(optimizer.defaults['eps'], 1e-7)
        self.assertEqual(optimizer.defaults['weight_decay'], .01)
        algorithm.client_train(0, loaders[0], 0)
        self.assertIs(algorithm.optimizers[0], optimizer)
        self.assertEqual(optimizer.state[algorithm.client_model[0].ctx]['step'].item(), 2)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'trip.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, _ = self.algorithm_and_loaders()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            self.assertEqual(load_resume(restored, path, tracker=restored_tracker)['start_iter'], 1)
            for current in (algorithm, restored):
                for cid in (0, 1):
                    current.client_train(cid, loaders[cid], 1)
                current.server_aggre()
        self.assertIsNot(algorithm.optimizers[0], optimizer)
        self.assertAlmostEqual(algorithm.optimizers[0].param_groups[0]['lr'], .0004)
        self.assertEqual(algorithm.optimizers[0].state[algorithm.client_model[0].ctx]['step'].item(), 1)
        for old, new in zip([algorithm.server_model, *algorithm.client_model],
                            [restored.server_model, *restored.client_model]):
            for name, value in old.state_dict().items():
                torch.testing.assert_close(new.state_dict()[name], value, rtol=0, atol=0)

    def test_defaults_budget_and_recipe_fingerprint(self):
        args = parse_args(['--alg', 'tripclip'])
        self.assertEqual((args.model, args.lr, args.weight_decay), ('biomedclip_trip', .0005, .01))
        self.assertEqual(args.trip_experts * args.n_ctx, parse_args(['--alg', 'promptfl']).n_ctx)
        fingerprint = _experiment_fingerprint(args)
        args.trip_gamma = .9
        self.assertNotEqual(_experiment_fingerprint(args), fingerprint)

    def test_preprocessing_and_incomplete_round_guards(self):
        from PIL import Image
        from torch.utils.data import Subset

        algorithm, _ = self.algorithm_and_loaders()
        with self.assertRaises(RuntimeError):
            algorithm.server_aggre()
        dataset = SimpleNamespace(transform=None)
        loader = SimpleNamespace(dataset=Subset(dataset, [0]))
        algorithm.args.unseen_data = SimpleNamespace(dataset=SimpleNamespace(transform=None))
        algorithm.attach_eval_loaders([loader], [None])
        image = Image.new('RGB', (300, 260), 'white')
        transformed = dataset.transform(image)
        self.assertEqual(transformed.shape, (3, 224, 224))
        torch.testing.assert_close(transformed, dataset.transform(image), rtol=0, atol=0)
        torch.testing.assert_close(transformed, algorithm.args.unseen_data.dataset.transform(image))


if __name__ == '__main__':
    unittest.main()
