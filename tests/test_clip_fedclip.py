"""FedCLIP contrastive training, frozen text cache and Adam round boundaries."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.fedclip import fedclip, fedclip_contrastive_loss
from main_leave_one_out import parse_args
from network.CLIP.models import BiomedCLIPFedCLIPClassifier
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import (
    _metadata_fingerprint, _server_eval_for_client,
    load_resume, save_last_checkpoint,
)
from util.clip.model_selection import _set_label_space


def tokenize(texts):
    vectors = {'alpha': [1., 0., 0., 1.], 'beta': [0., 1., 0., 1.],
               'gamma': [0., 0., 1., 1.]}
    return torch.tensor([vectors[text.split()[-1].rstrip('.')] for text in texts])


class TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.8))
        self.text = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.8))
        self.logit_scale = nn.Parameter(torch.tensor(.7))
        self.text_calls = []

    def encode_text(self, tokens):
        self.text_calls.append((self.text.training, torch.is_grad_enabled()))
        return self.text(tokens)


def make_model():
    backbone = TinyCLIP()
    with patch('network.CLIP.models.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.CLIP.models.open_clip.get_tokenizer', return_value=tokenize), \
            patch('network.CLIP.models.BIOMEDCLIP_FEAT_DIM', 4):
        model = BiomedCLIPFedCLIPClassifier(3, ['alpha', 'beta', 'gamma'])
    return model, backbone


class FedCLIPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def algorithm(self):
        args = parse_args(['--alg', 'fedclip', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        server, _ = make_model()
        clients = [copy.deepcopy(server) for _ in range(3)]
        with patch('alg.CLIP.fedclip.modelsel', return_value=(server, clients, [.5, .5, 0.])):
            return fedclip(args)

    @staticmethod
    def batch():
        return [(torch.randn(4, 4), torch.tensor([2, 0, 2, 1]))]

    def test_entry_defaults_and_explicit_configuration(self):
        args = parse_args(['--alg', 'fedclip'])
        self.assertEqual((args.model, args.lr, args.weight_decay), ('biomedclip_fedclip', 5e-5, .2))
        self.assertEqual((args.batch, args.wk_iters, args.iters), (32, 1, 200))
        custom = parse_args(['--alg', 'fedclip', '--lr', '.0001', '--weight_decay', '.1'])
        self.assertEqual((custom.lr, custom.weight_decay), (.0001, .1))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(['--alg', 'fedclip', '--model', 'biomedclip_lora'])

    def test_batch_loss_and_gradients_equal_direct_image_text_pairs_with_duplicates(self):
        features = torch.randn(4, 6, requires_grad=True)
        texts = F.normalize(torch.randn(5, 6), dim=-1)
        labels = torch.tensor([2, 0, 2, 1])
        normalized = F.normalize(features, dim=-1)
        loss = fedclip_contrastive_loss(3. * normalized @ texts.t(), labels)
        # Independent reference: explicitly assemble one text per image and
        # take the log probability of each diagonal image/text pair.
        paired_texts = torch.stack([texts[label] for label in labels])
        similarity = 3. * normalized @ paired_texts.t()
        reference = -(F.log_softmax(similarity, dim=1).diag().mean()
                      + F.log_softmax(similarity, dim=0).diag().mean()) / 2
        torch.testing.assert_close(loss, reference)
        actual_gradient = torch.autograd.grad(loss, features, retain_graph=True)[0]
        expected_gradient = torch.autograd.grad(reference, features)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient)
        self.assertFalse(torch.isclose(loss, F.cross_entropy(3. * normalized @ texts.t(), labels)))

    def test_training_step_matches_reference_adapter_update(self):
        algorithm = self.algorithm()
        reference = copy.deepcopy(algorithm.client_model[0])
        images, labels = self.batch()[0]
        features = reference.visual(images)
        adapted = F.normalize(features * reference.img_adap(features), dim=1)
        paired_text = torch.stack([reference.text_features[label] for label in labels])
        logits = reference.logit_scale.exp() * adapted @ paired_text.t()
        indices = torch.arange(len(labels))
        expected_loss = (F.cross_entropy(logits, indices) + F.cross_entropy(logits.t(), indices)) / 2
        optimizer = torch.optim.Adam(reference.img_adap.parameters(), lr=5e-5,
                                     betas=(.9, .98), eps=1e-6, weight_decay=.2)
        expected_loss.backward()
        optimizer.step()
        loss, _ = algorithm.client_train(0, [(images, labels)], 0)
        self.assertAlmostEqual(loss, expected_loss.item(), places=6)
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(algorithm.client_model[0].state_dict()[name], value)

    def test_cache_and_backbone_are_deterministic_and_only_adapter_has_gradients(self):
        model, backbone = make_model()
        self.assertEqual(backbone.text_calls, [(False, False)])
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
        with torch.no_grad():
            expected = F.normalize(backbone.encode_text(tokenize(
                ['This is a dermoscopic image of alpha.',
                 'This is a dermoscopic image of beta.',
                 'This is a dermoscopic image of gamma.'])), dim=-1)
        torch.testing.assert_close(model.text_features, expected, rtol=0, atol=0)
        for mode in (True, False, True):
            self.assertIs(model.train(mode), model)
            self.assertEqual(model.img_adap.training, mode)
            self.assertTrue(all(not m.training for m in model.visual.modules()))
        images, labels = self.batch()[0]
        logits = model(images)
        torch.testing.assert_close(logits, model(images), rtol=0, atol=0)
        fedclip_contrastive_loss(logits, labels).backward()
        for name, parameter in model.named_parameters():
            if name.startswith('img_adap.'):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.)
            else:
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
        self.assertFalse(model.text_features.requires_grad or model.logit_scale.requires_grad)

    def test_singleton_tail_and_all_singleton_loaders_do_not_update(self):
        algorithm = self.algorithm()
        before = copy.deepcopy(algorithm.client_model[0].state_dict())
        singleton = [(torch.randn(1, 4), torch.tensor([1]))]
        self.assertEqual(algorithm.client_train(0, singleton, 0), (0., 0.))
        self.assertFalse(algorithm.optimizers[0].state)
        for key, value in before.items():
            torch.testing.assert_close(algorithm.client_model[0].state_dict()[key], value, rtol=0, atol=0)
        model = algorithm.client_model[0]
        with patch.object(model, 'forward', wraps=model.forward) as forward:
            algorithm.client_train(0, self.batch() + singleton, 0)
        self.assertEqual(forward.call_count, 1)
        self.assertTrue(all(state['step'] == 1 for state in algorithm.optimizers[0].state.values()))

    def test_adam_is_shared_within_round_and_reset_for_each_client_next_round(self):
        algorithm = self.algorithm()
        batch = self.batch()
        algorithm.client_train(0, batch, 0)
        first = algorithm.optimizers[0]
        algorithm.client_train(0, batch, 0)
        self.assertIs(algorithm.optimizers[0], first)
        self.assertTrue(all(s['step'] == 2 for s in first.state.values()))
        algorithm.client_train(1, batch, 0)
        second = algorithm.optimizers[1]
        algorithm.server_aggre()
        algorithm.client_train(0, batch, 1)
        self.assertIsNot(algorithm.optimizers[0], first)
        self.assertIs(algorithm.optimizers[1], second)
        self.assertTrue(all(s['step'] == 1 for s in algorithm.optimizers[0].state.values()))
        algorithm.client_train(1, batch, 1)
        self.assertIsNot(algorithm.optimizers[1], second)
        self.assertEqual(algorithm.optimizer_rounds, [1, 1, -1])
        self.assertFalse(algorithm.optimizers[2].state)

    def test_evaluation_remains_class_bacc_and_accepts_singletons(self):
        algorithm = self.algorithm()
        labels = torch.tensor([0] * 8 + [1, 2])
        loader = DataLoader(TensorDataset(torch.randn(10, 4), labels), batch_size=3)
        def predict(images):
            return torch.tensor([[10., 0., -1.]]).repeat(len(images), 1)
        with patch.object(algorithm.server_model, 'forward', side_effect=predict), \
                patch.object(algorithm.client_model[0], 'forward', side_effect=predict):
            self.assertAlmostEqual(algorithm.server_eval(loader)[1], 1 / 3)
            self.assertAlmostEqual(algorithm.client_eval(0, loader)[1], 1 / 3)

    def test_client_label_order_and_server_temporary_swap_preserve_adapters(self):
        algorithm = self.algorithm()
        original = algorithm.server_model.text_features.clone()
        local_texts = original[[2, 0]]
        with patch('util.clip.model_selection._build_text_features', return_value=local_texts):
            _set_label_space(algorithm.client_model[0], ['gamma', 'alpha'], 'cpu')
        images = torch.randn(3, 4)
        torch.testing.assert_close(algorithm.client_model[0](images), algorithm.server_model(images)[:, [2, 0]])
        algorithm.client_train(0, [(images, torch.tensor([0, 1, 0]))], 0)
        algorithm.args.client_label_names = [['gamma', 'alpha'], None, None]
        adapter = algorithm.server_model.img_adap[0].weight
        with patch('util.clip.model_selection._build_text_features', return_value=local_texts):
            _server_eval_for_client(algorithm.args, algorithm,
                                   [(images, torch.tensor([0, 1, 0]))], 0)
        self.assertIs(algorithm.server_model.img_adap[0].weight, adapter)
        torch.testing.assert_close(algorithm.server_model.text_features, original, rtol=0, atol=0)

    def test_resume_matches_uninterrupted_next_round_and_rejects_old_recipe(self):
        algorithm = self.algorithm()
        batch = self.batch()
        for cid in (0, 1):
            algorithm.client_train(cid, batch, 0)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm)
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(tmp) / 'fedclip.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored = self.algorithm()
            resumed = load_resume(restored, path, tracker=CLIPEfficiencyTracker(restored))
            self.assertEqual(resumed['start_iter'], 1)
            self.assertEqual(restored.optimizer_rounds, [0, 0, -1])
            for active in (algorithm, restored):
                for cid in (0, 1):
                    active.client_train(cid, batch, 1)
                    self.assertTrue(all(s['step'] == 1 for s in active.optimizers[cid].state.values()))
                active.server_aggre()
            for name, value in algorithm.server_model.state_dict().items():
                torch.testing.assert_close(restored.server_model.state_dict()[name], value, rtol=0, atol=0)
            # A pre-fix checkpoint can have identical tensor shapes and user
            # arguments. Removing its absent recipe must still reject resume.
            last = Path(tmp) / 'fedclip_last.pth'
            state = torch.load(last, weights_only=False)
            del state['experiment_metadata']['identity']['clip_fedclip_recipe']
            del state['algorithm_state']
            state['experiment_fingerprint'] = _metadata_fingerprint(state['experiment_metadata'])
            torch.save(state, last)
            fresh = self.algorithm()
            self.assertIsNone(load_resume(fresh, path, tracker=CLIPEfficiencyTracker(fresh)))
            self.assertEqual(fresh.optimizer_rounds, [-1, -1, -1])


if __name__ == '__main__':
    unittest.main()
