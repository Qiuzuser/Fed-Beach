"""Useful checks migrated from the historical verification scripts.

Small CPU fixtures exercise the real constructors/loaders/aggregation functions.
No pretrained models, image datasets, network access, or CUDA are required.
"""
import contextlib
import copy
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from alg.algs import get_algorithm_class
from alg.bitfit import _bitfit_communication
from alg.lppp import _lppp_communication, _per_class_mean, _per_class_sum
from datautil.prepare_data import fed_isic2019, get_data
from network.models import (
    BiomedCLIPBitFitClassifier, BiomedCLIPLastKBlocksClassifier,
    BiomedCLIPLPPClassifier,
)
from tools.aggregate_results import METHOD_ORDER, EXTRA_METHOD_ORDER


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(4, 4)
        self.attn.proj = nn.Linear(4, 4)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(4, 4)
        self.mlp.fc2 = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 4)
        self.trunk = nn.Module()
        self.trunk.blocks = nn.ModuleList([TinyBlock() for _ in range(4)])
        self.trunk.norm = nn.LayerNorm(4)

    def forward(self, x):
        return self.projection(x)


class TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = TinyVisual()
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def encode_text(self, tokens):
        return F.one_hot(tokens % 4, num_classes=4).float()


class MigratedMethodTests(unittest.TestCase):
    def model(self, cls, **kwargs):
        with patch('network.models.open_clip.create_model_and_transforms',
                   return_value=(TinyCLIP(), None, None)), \
                patch('network.models.open_clip.get_tokenizer',
                      return_value=lambda prompts: torch.arange(len(prompts))), \
                patch('network.models.BIOMEDCLIP_FEAT_DIM', 4):
            return cls(num_classes=3, label_names=['a', 'b', 'c'], **kwargs)

    def test_all_current_clip_methods_and_datasets_are_registered(self):
        for alg, _, _, _, _ in METHOD_ORDER + EXTRA_METHOD_ORDER:
            with self.subTest(algorithm=alg):
                self.assertTrue(issubclass(get_algorithm_class(alg), nn.Module))
        for dataset in ('fed_isic2019', 'fed_gdr', 'fed_camelyon17', 'fed_covidxr'):
            self.assertTrue(callable(get_data(dataset)))

    def test_bitfit_constructor_only_trains_visual_biases(self):
        model = self.model(BiomedCLIPBitFitClassifier)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        expected = {'visual.' + name for name, _ in model.visual.named_parameters()
                    if 'bias' in name}
        self.assertTrue(expected)
        self.assertEqual(trainable, expected)
        self.assertIn('text_features', dict(model.named_buffers()))
        self.assertFalse(hasattr(model, 'fc'), 'current BitFit uses a frozen text head')

    def test_selective_constructor_only_enables_chosen_original_blocks(self):
        model = self.model(BiomedCLIPLastKBlocksClassifier, k=2)
        model.select_blocks([1, 3])
        actual = {name for name, p in model.named_parameters() if p.requires_grad}
        expected = {
            f'visual.trunk.blocks.{index}.{module}.{parameter}'
            for index in (1, 3)
            for module in ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2', 'norm')
            for parameter in ('weight', 'bias')
        }
        self.assertEqual(actual, expected)
        self.assertIn('text_features', dict(model.named_buffers()))

    def test_lppp_mixes_logits_and_backpropagates_to_alpha_only_with_head(self):
        model = self.model(BiomedCLIPLPPClassifier)
        x = torch.tensor([[1., 2., 3., 4.], [2., 3., 4., 5.]])
        with torch.no_grad():
            model.alpha_vec.copy_(torch.tensor([[0.5, 1.0, 2.0]]))
        features = F.normalize(model.visual(x), dim=-1)
        expected = model.fc(features) + model.alpha_vec * (features @ model.text_weights)
        logits = model(x)
        torch.testing.assert_close(logits, expected)
        logits.sum().backward()
        self.assertIsNotNone(model.fc.bias.grad)
        self.assertGreater(model.alpha_vec.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.visual.parameters()))

    def test_class_statistics_handle_absent_classes(self):
        features = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        labels = torch.tensor([0, 0, 2])
        torch.testing.assert_close(
            _per_class_sum(features, labels, 3), torch.tensor([[4., 6.], [0., 0.], [5., 6.]]))
        torch.testing.assert_close(
            _per_class_mean(features, labels, 3), torch.tensor([[2., 3.], [0., 0.], [5., 6.]]))

    def test_bitfit_and_lppp_aggregation_preserves_frozen_parameters(self):
        # Dynamic per-client selective aggregation is covered by
        # test_clip_selective_layer (including unique layers and held-out clients).
        for communicate in (_bitfit_communication, _lppp_communication):
            with self.subTest(communicate=communicate.__name__):
                server = nn.Module()
                server.fc = nn.Linear(2, 2)
                server.alpha_vec = nn.Parameter(torch.zeros(1, 2))
                server.frozen = nn.Parameter(torch.tensor([123.]), requires_grad=False)
                clients = [copy.deepcopy(server) for _ in range(3)]
                for value, client in zip((2., 6., 100.), clients):
                    with torch.no_grad():
                        for parameter in client.parameters():
                            parameter.fill_(value)
                communicate(server, clients, [0.25, 0.75, 0.])
                for name, parameter in server.named_parameters():
                    expected = 5. if parameter.requires_grad else 123.
                    torch.testing.assert_close(parameter, torch.full_like(parameter, expected))
                    if parameter.requires_grad:
                        for client in clients:
                            torch.testing.assert_close(dict(client.named_parameters())[name], parameter)
                self.assertEqual([client.frozen.item() for client in clients], [2., 6., 100.])


class MigratedDataTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame([
            {'client': cid, 'id': cid * 100 + i, 'label': i % 8, 'image': None}
            for cid in range(6) for i in range(80)])
        self.test = pd.DataFrame([
            {'client': cid, 'id': cid * 100 + i, 'label': i % 8, 'image': None}
            for cid in range(6) for i in range(80, 100)])

    def load(self, unseen):
        args = SimpleNamespace(root_dir='/unused/', batch=32, seed=7, unseen_client=unseen)
        with patch('datautil.prepare_data._load_isic_parquet',
                   return_value=(self.train, self.test)), contextlib.redirect_stdout(io.StringIO()):
            loaders = fed_isic2019(args)
        return args, loaders

    def test_six_clients_preserve_train_and_halve_test_reproducibly(self):
        args, loaders = self.load(-1)
        _, repeated = self.load(-1)
        self.assertEqual((args.n_clients, args.num_classes), (6, 8))
        self.assertEqual(args.dataset_split_protocol, 'isic2019_train80_test_halves_v1')
        for cid in range(6):
            sets = [set(group[cid].dataset.df['id']) for group in loaders]
            self.assertEqual([len(s) for s in sets], [80, 10, 10])
            self.assertEqual(sets[0], set(self.train[self.train.client == cid]['id']))
            self.assertEqual(sets[1] | sets[2],
                             set(self.test[self.test.client == cid]['id']))
            self.assertEqual(len(set.union(*sets)), 100)
            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
            for group, again in zip(loaders, repeated):
                self.assertEqual(group[cid].dataset.df['id'].tolist(),
                                 again[cid].dataset.df['id'].tolist())

    def test_odd_original_test_size_keeps_extra_sample_for_testing(self):
        self.test = self.test[self.test['id'] % 100 != 99]
        _, loaders = self.load(-1)
        for cid in range(6):
            sets = [set(group[cid].dataset.df['id']) for group in loaders]
            self.assertEqual([len(s) for s in sets], [80, 9, 10])
            self.assertFalse(sets[1] & sets[2])
            self.assertEqual(sets[1] | sets[2],
                             set(self.test[self.test.client == cid]['id']))

    def test_every_held_out_domain_is_excluded_and_uses_all_its_samples(self):
        for unseen in range(6):
            with self.subTest(unseen=unseen):
                args, loaders = self.load(unseen)
                self.assertTrue(all(group[unseen] is None for group in loaders))
                held_out = set(args.unseen_data.dataset.df['id'])
                self.assertEqual(held_out, set(range(unseen * 100, unseen * 100 + 100)))
                for cid in range(6):
                    if cid != unseen:
                        for group in loaders:
                            self.assertFalse(held_out & set(group[cid].dataset.df['id']))


if __name__ == '__main__':
    unittest.main()
