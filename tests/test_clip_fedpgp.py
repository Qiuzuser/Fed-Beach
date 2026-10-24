"""FedPGP sample weighting, heterogeneous prompts and frozen-backbone semantics."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.fedpgp import _fedpgp_communication, fedpgp
# Synthetic label spaces exercise model heterogeneity independently of removed datasets.
COVIDXR_GLOBAL_LABELS = ['Normal', 'Pneumonia', 'COVID-19']
COVIDXR_CLIENT_LABELS = [COVIDXR_GLOBAL_LABELS, ['Normal', 'COVID-19'], ['Normal', 'Pneumonia'], COVIDXR_GLOBAL_LABELS]
from main_leave_one_out import parse_args
from network.CLIP.models import BiomedCLIPFedPGPClassifier
from tests.test_clip_efficiency import _FakePooler
from tests.test_clip_promptfl import TinyText, TinyTokenizer
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import (
    _experiment_metadata, _metadata_fingerprint, _server_eval_for_client,
    load_resume, save_last_checkpoint,
)
from util.clip.model_selection import _set_label_space, modelsel


def make_model(labels=('alpha', 'beta', 'gamma')):
    clip = nn.Module()
    clip.visual = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.9))
    clip.text = nn.Module()
    clip.text.transformer = TinyText()
    clip.text.pooler = _FakePooler()
    clip.text.proj = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.9))
    clip.text.config = SimpleNamespace(pad_token_id=0)
    clip.logit_scale = nn.Parameter(torch.tensor(.7))
    with patch('network.CLIP.models.open_clip.create_model_and_transforms', return_value=(clip, None, None)), \
            patch('network.CLIP.models.open_clip.get_tokenizer', return_value=TinyTokenizer()):
        return BiomedCLIPFedPGPClassifier(len(labels), n_ctx=2, bottleneck=2, label_names=labels)


class CLIPFedPGPTests(unittest.TestCase):
    def algorithm_and_loaders(self, attach=True):
        args = parse_args(['--alg', 'fedpgp', '--model', 'biomedclip_fedpgp',
                           '--device', 'cpu', '--iters', '3', '--n_ctx', '2', '--bottleneck', '2'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        args.client_label_names = [['beta', 'gamma'], ['gamma', 'alpha', 'beta'], ['alpha']]
        server = make_model()
        clients = [copy.deepcopy(server) for _ in range(3)]
        for model, labels in zip(clients, args.client_label_names):
            _set_label_space(model, labels, 'cpu')
        with patch('alg.CLIP.fedpgp.modelsel', return_value=(server, clients, [.5, .5, 0.])):
            algorithm = fedpgp(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % classes), batch_size=2)
                   for n, classes in ((4, 2), (12, 3))] + [None]
        if attach:
            algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_frozen_backbone_is_deterministic_but_prompt_parameters_receive_gradients(self):
        torch.manual_seed(11)
        model = make_model()
        for mode in (True, False, True):
            self.assertIs(model.train(mode), model)
            self.assertEqual(model.training, mode)
            for module in (model.visual, model.text_transformer, model.text_pooler, model.text_proj):
                self.assertTrue(all(not child.training for child in module.modules()))
        x = torch.randn(3, 4)
        first, second = model(x), model(x)
        for old, new in zip(first, second):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
        anchor, shared, personal, logits = first
        self.assertFalse(anchor.requires_grad)
        self.assertTrue(shared.requires_grad and personal.requires_grad)
        con_logits = torch.stack((nn.functional.cosine_similarity(anchor, shared),
                                 nn.functional.cosine_similarity(shared, personal)), dim=1) / .5
        loss = (nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]))
                + nn.functional.cross_entropy(con_logits, torch.zeros(3, dtype=torch.long)))
        loss.backward()
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad}, {'sigma', 'U', 'V'})
        for name, parameter in model.named_parameters():
            if name in ('sigma', 'U', 'V'):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.count_nonzero().item(), 0)
            else:
                self.assertIsNone(parameter.grad)

    def test_covidxr_model_selection_builds_each_clients_own_prompt_classes(self):
        args = SimpleNamespace(n_clients=len(COVIDXR_CLIENT_LABELS), unseen_client=3, dataset='fed_covidxr',
                               model='biomedclip_fedpgp', num_classes=len(COVIDXR_GLOBAL_LABELS),
                               label_names=COVIDXR_GLOBAL_LABELS, client_label_names=COVIDXR_CLIENT_LABELS)
        with patch('util.clip.model_selection.BiomedCLIPFedPGPClassifier', side_effect=lambda **kw: make_model(kw['label_names'])), \
                patch('util.clip.model_selection._build_text_features', side_effect=AssertionError('must rebuild learned prompts')):
            server, clients, _ = modelsel(args, 'cpu')
        self.assertEqual(server.num_classes, len(COVIDXR_GLOBAL_LABELS))
        for model, labels in zip(clients, COVIDXR_CLIENT_LABELS):
            model.eval()
            self.assertEqual(model.label_names, tuple(labels))
            self.assertEqual(model(torch.randn(1, 4)).shape, (1, len(labels)))
            for name in ('token_prefix', 'token_suffix', 'reference_embedding',
                         'reference_tokens', 'tokenized_prompts'):
                self.assertEqual(getattr(model, name).shape[0], len(labels))
        self.assertEqual(clients[1].num_classes, 2)
        old_logits = clients[1](torch.ones(1, 4))
        clients[1].set_class_labels(list(reversed(COVIDXR_CLIENT_LABELS[1])))
        torch.testing.assert_close(clients[1](torch.ones(1, 4)), old_logits.flip(1))

    def test_frozen_reference_has_its_own_text_and_attention_mask(self):
        model = make_model()
        texts = ['This is a dermoscopic image of alpha.',
                 'This is a dermoscopic image of beta.',
                 'This is a dermoscopic image of gamma.']
        ids = TinyTokenizer()(texts)
        mask = (ids != 0).long()
        torch.testing.assert_close(model.reference_tokens, ids)
        self.assertFalse(torch.equal(mask, (model.tokenized_prompts != 0).long()))
        with torch.no_grad():
            embeds = model.text_transformer.embeddings.word_embeddings(ids)
            encoded = model.text_transformer(inputs_embeds=embeds, attention_mask=mask)
            expected = nn.functional.normalize(model.text_proj(model.text_pooler(encoded, mask)), dim=-1)
        reference = model(torch.ones(1, 4))[0]
        torch.testing.assert_close(reference, expected)
        self.assertFalse(reference.requires_grad)
        with torch.no_grad():
            model.sigma.add_(1.)
            model.U.add_(1.)
        torch.testing.assert_close(model(torch.ones(1, 4))[0], reference, rtol=0, atol=0)

    def test_server_label_swap_restores_buffers_and_preserves_prompt_parameters(self):
        model = make_model()
        original = copy.deepcopy(model.state_dict())
        parameters = {name: getattr(model, name) for name in ('sigma', 'U', 'V')}
        args = SimpleNamespace(device='cpu', client_label_names=[['gamma', 'beta'], ['alpha']])
        observed = []

        def evaluate(_):
            model.eval()
            observed.append(model.label_names)
            self.assertEqual(model(torch.ones(1, 4)).shape[-1], model.num_classes)
            return 0., .5

        algorithm = SimpleNamespace(server_model=model, server_eval=evaluate)
        for client_id in (0, 1):
            _server_eval_for_client(args, algorithm, None, client_id)
        with patch.object(algorithm, 'server_eval', side_effect=RuntimeError('test evaluation error')):
            with self.assertRaises(RuntimeError):
                _server_eval_for_client(args, algorithm, None, 0)
        self.assertEqual(observed, [('gamma', 'beta'), ('alpha',)])
        self.assertEqual(model.label_names, ('alpha', 'beta', 'gamma'))
        for name, parameter in parameters.items():
            self.assertIs(getattr(model, name), parameter)
        for key, value in original.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)

    def test_sample_weighted_sigma_excludes_unseen_and_preserves_private_parameters(self):
        algorithm, _ = self.algorithm_and_loaders()
        self.assertEqual(algorithm.train_sample_counts, [4, 12, 0])
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        with torch.no_grad():
            for index, (model, value) in enumerate(zip(algorithm.client_model, (2., 6., float('nan')))):
                model.sigma.fill_(value)
                model.U.fill_(index + 1.)
                model.V.fill_(index + 2.)
        before = [copy.deepcopy(model.state_dict()) for model in algorithm.client_model]
        algorithm.server_aggre()
        torch.testing.assert_close(algorithm.server_model.sigma, torch.full((2, 4), 5.))
        self.assertEqual(algorithm.server_model.U.count_nonzero().item(), 0)
        self.assertEqual(algorithm.server_model.V.count_nonzero().item(), 0)
        for cid, model in enumerate(algorithm.client_model):
            for name, value in model.state_dict().items():
                if name == 'sigma' and cid != 2:
                    torch.testing.assert_close(value, algorithm.server_model.sigma)
                else:
                    torch.testing.assert_close(value, before[cid][name], rtol=0, atol=0, equal_nan=True)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        overall = tracker.snapshot()['overall']
        self.assertEqual(overall['cumulative_upload_bytes'], 2 * 2 * 4 * 4)
        self.assertEqual(overall['cumulative_download_bytes'], 2 * 2 * 4 * 4)

    def test_loader_validation_and_held_out_data_never_enters_sample_counts(self):
        algorithm, loaders = self.algorithm_and_loaders(attach=False)
        with self.assertRaises(RuntimeError):
            algorithm.server_aggre()
        with self.assertRaises(RuntimeError):
            algorithm.client_train(0, loaders[0], 0)
        with self.assertRaises(ValueError):
            algorithm.attach_train_loaders(loaders[:-1])
        with self.assertRaises(ValueError):
            algorithm.attach_train_loaders([None, loaders[1], None])

        class HeldOutLoader:
            @property
            def dataset(self):
                raise AssertionError('held-out data must not be inspected for weighting')

        algorithm.attach_train_loaders(loaders[:2] + [HeldOutLoader()])
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        with self.assertRaises(RuntimeError):
            algorithm.client_train(2, None, 0)
        with self.assertRaises(RuntimeError):
            algorithm.attach_train_loaders(loaders)
        for weights in ([.25, .75], [-1., 2., 0.], [.25, .25, 0.], [float('nan'), 1., 0.]):
            with self.assertRaises(ValueError):
                _fedpgp_communication(algorithm.server_model, algorithm.client_model, weights)

    def test_resume_preserves_weighting_momentum_and_class_buffers(self):
        torch.manual_seed(23)
        algorithm, loaders = self.algorithm_and_loaders()
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / 'fedpgp.pth')
            save_last_checkpoint(algorithm, checkpoint, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, _ = self.algorithm_and_loaders()
            restored_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            self.assertEqual(load_resume(restored, checkpoint, tracker=restored_tracker)['start_iter'], 1)
            for current in (algorithm, restored):
                for cid in (0, 1):
                    current.client_train(cid, loaders[cid], 1)
                current.server_aggre()
        for old, new in zip([algorithm.server_model, *algorithm.client_model],
                            [restored.server_model, *restored.client_model]):
            self.assertEqual(new.label_names, old.label_names)
            for name, value in old.state_dict().items():
                torch.testing.assert_close(new.state_dict()[name], value, rtol=0, atol=0)
        for old, new in zip(algorithm.optimizers, restored.optimizers):
            for key, item in old.state_dict()['state'].items():
                torch.testing.assert_close(new.state_dict()['state'][key]['momentum_buffer'],
                                           item['momentum_buffer'], rtol=0, atol=0)
        state = copy.deepcopy(restored.clip_checkpoint_state_dict())
        state['train_sample_counts'][0] += 1
        with self.assertRaises(ValueError):
            restored.validate_clip_checkpoint_state_dict(state)

    def test_old_recipe_and_label_order_have_different_checkpoint_fingerprints(self):
        algorithm, _ = self.algorithm_and_loaders()
        metadata = copy.deepcopy(_experiment_metadata(algorithm.args))
        old = copy.deepcopy(metadata)
        del old['identity']['clip_fedpgp_recipe']
        self.assertNotEqual(_metadata_fingerprint(old), _metadata_fingerprint(metadata))
        algorithm.args.client_label_names[0].reverse()
        changed = _experiment_metadata(algorithm.args)
        self.assertNotEqual(_metadata_fingerprint(changed), _metadata_fingerprint(metadata))


if __name__ == '__main__':
    unittest.main()
