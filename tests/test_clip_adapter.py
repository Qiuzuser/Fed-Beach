"""Released CLIP-Adapter numerics, frozen scope and federated training/resume."""
import ast
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import transforms

from alg.clipadapter import clipadapter, _clipadapter_communication
from main_leave_one_out import parse_args, run_single_experiment
from network.models import BiomedCLIPAdapterClassifier
from tests.test_clip_fedclip import TinyCLIP, tokenize
from util.clip_efficiency import CLIPEfficiencyTracker
from util.evalandprint import (
    _experiment_fingerprint, _metadata_fingerprint, _server_eval_for_client,
    load_resume, save_last_checkpoint,
)
from util.modelsel import _set_label_space


def make_model():
    backbone = TinyCLIP()
    backbone.visual = nn.Sequential(nn.Linear(4, 4), nn.Softplus(), nn.Dropout(.9))
    with patch('network.models.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.models.open_clip.get_tokenizer', return_value=tokenize), \
            patch('network.models.BIOMEDCLIP_FEAT_DIM', 4):
        model = BiomedCLIPAdapterClassifier(3, ['alpha', 'beta', 'gamma'])
    # Positive matrices keep the tiny fixture's ReLUs active for gradient checks.
    with torch.no_grad():
        for parameter in model.adapter.parameters():
            parameter.uniform_(.1, .4)
    return model, backbone


class CLIPAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def algorithm(self, attach=True, **kwargs):
        args = parse_args(['--alg', 'clipadapter', '--device', 'cpu', '--iters', '3'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        for name, value in kwargs.items():
            setattr(args, name, value)
        server, backbone = make_model()
        with patch('alg.clipadapter.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = clipadapter(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 3), batch_size=2)
                   for n in (4, 12)] + [None]
        if attach:
            algorithm.attach_train_loaders(loaders)
        return algorithm, loaders, backbone

    def test_defaults_validation_and_recipe_fingerprint(self):
        args = parse_args(['--alg', 'clipadapter'])
        self.assertEqual((args.model, args.lr, args.weight_decay), ('biomedclip_adapter', 1e-5, 5e-4))
        self.assertEqual((args.adapter_ratio, args.adapter_reduction), (.2, 4))
        self.assertEqual((args.iters, args.wk_iters, args.batch), (200, 1, 32))
        old = _experiment_fingerprint(args)
        args.adapter_ratio = .5
        self.assertNotEqual(old, _experiment_fingerprint(args))
        for flags in (['--model', 'biomedclip_lora'], ['--lr', '0'],
                      ['--adapter_ratio', 'nan'], ['--adapter_ratio', '2'],
                      ['--adapter_reduction', '0'], ['--weight_decay', '-1'], ['--iters', '0']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--alg', 'clipadapter', *flags])

    def test_frozen_towers_cache_and_training_mode(self):
        model, backbone = make_model()
        self.assertEqual(backbone.text_calls, [(False, False)])
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad},
                         {'adapter.0.weight', 'adapter.2.weight'})
        model.train()
        self.assertTrue(model.adapter.training)
        self.assertFalse(model.visual.training)
        x = torch.randn(5, 4)
        logits = model(x)
        torch.testing.assert_close(logits, model(x), atol=0, rtol=0)
        F.cross_entropy(logits, torch.tensor([0, 1, 2, 0, 1])).backward()
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in model.adapter.parameters()))
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        self.assertEqual(model.full_biomedclip_params, sum(p.numel() for p in backbone.parameters()))

    def test_forward_and_gradients_match_released_adapter_and_customclip(self):
        source = Path('/data/zlh/code/CLIP/CLIP-Adapter/clip_adapter.py')
        if not source.exists():
            self.skipTest('optional official repository is not installed')
        tree = ast.parse(source.read_text())
        module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.ClassDef)
                                 and node.name in ('Adapter', 'CustomCLIP')], type_ignores=[])
        namespace = {'torch': torch, 'nn': nn}
        exec(compile(module, str(source), 'exec'), namespace)
        model, _ = make_model()
        # Instantiate the released forward with the backbone's feature dimension;
        # its original constructor hardcodes RN50's 1024-dimensional output.
        official = namespace['CustomCLIP'].__new__(namespace['CustomCLIP'])
        nn.Module.__init__(official)
        official.image_encoder = copy.deepcopy(model.visual)
        official.text_encoder = lambda: model.text_features.detach().clone()
        official.logit_scale = model.logit_scale.detach().clone()
        official.dtype = torch.float32
        official.adapter = namespace['Adapter'](4, 4)
        official.adapter.fc.load_state_dict(model.adapter.state_dict())
        x, y = torch.randn(7, 4), torch.tensor([0, 1, 2, 0, 1, 2, 1])
        actual, expected = model(x), official(x)
        torch.testing.assert_close(actual, expected)
        F.cross_entropy(actual, y).backward()
        F.cross_entropy(expected, y).backward()
        for a, b in zip(model.adapter.parameters(), official.adapter.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_sgd_updates_match_reference_and_preserve_backbone(self):
        algorithm, loaders, _ = self.algorithm()
        actual = algorithm.client_model[0]
        expected = copy.deepcopy(actual)
        frozen = {n: p.detach().clone() for n, p in actual.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.SGD(expected.adapter.parameters(), lr=1e-5,
                                    momentum=.9, weight_decay=5e-4)
        expected.train()
        for x, y in loaders[0]:
            optimizer.zero_grad()
            F.cross_entropy(expected(x), y).backward()
            optimizer.step()
        result = algorithm.client_train(0, loaders[0], 0)
        self.assertEqual(result[2]['learning_rate'], 1e-5)
        for name, p in actual.named_parameters():
            torch.testing.assert_close(p, expected.state_dict()[name], atol=0, rtol=0)
            if name in frozen:
                torch.testing.assert_close(p, frozen[name], atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(actual.adapter.parameters(), algorithm.server_model.adapter.parameters())))
        self.assertEqual(algorithm.schedulers[0].last_epoch, 1)
        self.assertEqual(algorithm.schedulers[1].last_epoch, 0)
        self.assertIsNone(algorithm.schedulers[2])

    def test_sample_weighting_heldout_isolation_bacc_and_payload(self):
        algorithm, loaders, _ = self.algorithm()
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        buffers = [m.text_features.clone() for m in algorithm.client_model]
        with torch.no_grad():
            for m, value in zip(algorithm.client_model, (2., 6., float('nan'))):
                for p in m.adapter.parameters():
                    p.fill_(value)
        algorithm.server_aggre()
        for p in algorithm.server_model.adapter.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 5.))
        for cid in (0, 1):
            for a, b in zip(algorithm.client_model[cid].parameters(), algorithm.server_model.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(algorithm.client_eval(cid, loaders[cid]), algorithm.server_eval(loaders[cid]))
        for p in algorithm.client_model[2].adapter.parameters():
            self.assertTrue(torch.isnan(p).all())
        for m, old in zip(algorithm.client_model, buffers):
            torch.testing.assert_close(m.text_features, old, atol=0, rtol=0)
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        stats = tracker.snapshot()['overall']
        self.assertEqual(stats['cumulative_upload_bytes'], 2 * 8 * 4)
        self.assertEqual(stats['cumulative_download_bytes'], 2 * 8 * 4)
        with self.assertRaises(ValueError):
            _clipadapter_communication(algorithm.server_model, algorithm.client_model, [.5, .75, 0.])
        with self.assertRaises(RuntimeError):
            algorithm.client_train(2, loaders[0], 0)
        # Imbalanced labels distinguish BACC from ordinary accuracy.
        data = DataLoader(TensorDataset(torch.zeros(10, 4), torch.tensor([0] * 9 + [1])), batch_size=10)
        with patch.object(algorithm.server_model, 'forward', return_value=torch.tensor([[2., 0., 0.]] * 10)):
            self.assertEqual(algorithm.server_eval(data)[1], .5)

    def test_heterogeneous_labels_and_server_restore(self):
        algorithm, loaders, backbone = self.algorithm()
        server = algorithm.server_model
        before = server.text_features.clone()
        weights = copy.deepcopy(server.adapter.state_dict())
        with patch('util.modelsel.open_clip', create=True), \
                patch('open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
                patch('open_clip.get_tokenizer', return_value=tokenize), \
                patch('util.modelsel._TEXT_FEATURE_CACHE', {}):
            _set_label_space(algorithm.client_model[0], ['beta', 'alpha'], 'cpu')
            self.assertEqual(algorithm.client_model[0](torch.randn(2, 4)).shape, (2, 2))
            args = SimpleNamespace(client_label_names=[['beta', 'alpha']], device='cpu')
            seen = []
            with patch.object(algorithm, 'server_eval', side_effect=lambda _: seen.append(server.label_names)):
                _server_eval_for_client(args, algorithm, loaders[0], 0)
            self.assertEqual(seen, [('beta', 'alpha')])
            self.assertEqual(server.label_names, ('alpha', 'beta', 'gamma'))
            torch.testing.assert_close(server.text_features, before, atol=0, rtol=0)
        for name, value in weights.items():
            torch.testing.assert_close(server.adapter.state_dict()[name], value, atol=0, rtol=0)

    def test_epoch_schedule_resume_and_old_recipe_rejection(self):
        algorithm, loaders, _ = self.algorithm()
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm, [0, 1])
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(tmp) / 'adapter.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, _, _ = self.algorithm()
            resumed_tracker = CLIPEfficiencyTracker(restored, [0, 1])
            self.assertEqual(load_resume(restored, path, tracker=resumed_tracker)['start_iter'], 1)
            for active in (algorithm, restored):
                for cid in (0, 1):
                    active.client_train(cid, loaders[cid], 1)
                active.server_aggre()
            for name, value in algorithm.server_model.state_dict().items():
                torch.testing.assert_close(restored.server_model.state_dict()[name], value, atol=0, rtol=0)
            self.assertAlmostEqual(restored.optimizers[0].param_groups[0]['lr'], 1e-5 * (1 + math.cos(math.pi / 3)) / 2)
            self.assertEqual(tracker.complete_round(), resumed_tracker.complete_round())
            for old, new in zip(algorithm.optimizers, restored.optimizers):
                for key, item in old.state_dict()['state'].items():
                    torch.testing.assert_close(new.state_dict()['state'][key]['momentum_buffer'],
                                               item['momentum_buffer'], atol=0, rtol=0)
            checkpoint = Path(tmp) / 'adapter_last.pth'
            state = torch.load(checkpoint, weights_only=False)
            del state['experiment_metadata']['identity']['clip_adapter_recipe']
            state['experiment_fingerprint'] = _metadata_fingerprint(state['experiment_metadata'])
            torch.save(state, checkpoint)
            self.assertIsNone(load_resume(restored, path))
        changed = copy.deepcopy(algorithm.clip_checkpoint_state_dict())
        changed['schedulers'][0]['max_epochs'] = 4
        with self.assertRaises(ValueError):
            algorithm.validate_clip_checkpoint_state_dict(changed)

    def test_coop_preprocessing_isolates_training_from_validation(self):
        base = TensorDataset(torch.randn(4, 4), torch.arange(4))
        base.transform = None
        train_loader = DataLoader(Subset(base, [0, 1]), batch_size=2)
        val_loader = DataLoader(Subset(base, [2, 3]), batch_size=2)
        clipadapter._prepare_loader(train_loader, training=True)
        clipadapter._prepare_loader(val_loader)
        train_ops = train_loader.dataset.dataset.transform.transforms
        eval_ops = val_loader.dataset.dataset.transform.transforms
        self.assertIsInstance(train_ops[0], transforms.RandomResizedCrop)
        self.assertIsInstance(train_ops[1], transforms.RandomHorizontalFlip)
        self.assertIsInstance(eval_ops[0], transforms.Resize)
        self.assertIsInstance(eval_ops[1], transforms.CenterCrop)
        self.assertEqual(train_ops[0].interpolation, transforms.InterpolationMode.BICUBIC)
        self.assertIsNone(base.transform)

    def test_actual_entry_writes_checkpoints_config_losses_and_test_metrics(self):
        algorithm, loaders, _ = self.algorithm(attach=False, iters=1, record_details=True)
        args = algorithm.args
        args.unseen_data = loaders[0]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args.save_path = tmp
            with patch('main_leave_one_out.get_data', return_value=lambda _: (loaders, loaders, loaders)), \
                    patch('main_leave_one_out.algs.get_algorithm_class', return_value=lambda _: algorithm):
                run_single_experiment(args, 2)
            configs = list(Path(tmp).glob('*_config.json'))
            self.assertEqual(len(configs), 1)
            config = json.loads(configs[0].read_text())
            self.assertEqual(config['aggregation_weights'], [.25, .75, 0.])
            self.assertEqual(config['experiment_metadata']['identity']['clip_adapter_recipe']['momentum'], .9)
            self.assertTrue(list(Path(tmp).glob('*_training_components.png')))
            self.assertTrue(list(Path(tmp).glob('*_training_components.csv')))
            self.assertTrue(list(Path(tmp).glob('*_last.pth')))
            self.assertTrue(list(Path(tmp).glob('*_metrics.csv')))
            self.assertTrue(list(Path(tmp).glob('*_result.txt')))


if __name__ == '__main__':
    unittest.main()
