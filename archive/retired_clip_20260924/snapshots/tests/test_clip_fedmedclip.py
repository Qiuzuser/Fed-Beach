"""FedMedCLIP masks, joint objective, heterogeneous labels, wire protocol and resume."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from alg.fedmedclip import fedmedclip, fedmedclip_full, fedmedclip_fam_only, fedmedclip_objective, ensemble_probabilities
from datautil.prepare_data import COVIDXR_CLIENT_LABELS, COVIDXR_GLOBAL_LABELS
from main_leave_one_out import parse_args
from network.models import BiomedCLIPFedMedCLIPClassifier
from network.fedmedclip_mlp import MaskedLinear, FeatureInstanceNorm
from tests.test_clip_fedclip import TinyCLIP
from util.clip_efficiency import CLIPEfficiencyTracker
from util.clip_recording import write_run_config, record_training, refresh_curves
from util.evalandprint import _server_eval_for_client, load_resume, save_last_checkpoint, _metadata_fingerprint
from util.fedmedclip_codec import pack_fam, unpack_fam
from util.modelsel import _set_label_space, modelsel


def tokenize(texts):
    return torch.tensor([[sum(map(ord, s)) % 17, sum((i+1)*ord(c) for i, c in enumerate(s)) % 19,
                          len(s) % 23, 1.] for s in texts], dtype=torch.float32)


def make_model(labels=('alpha', 'beta', 'gamma')):
    backbone = TinyCLIP()
    with patch('network.models.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.models.open_clip.get_tokenizer', return_value=tokenize), \
            patch('network.models.BIOMEDCLIP_FEAT_DIM', 4):
        model = BiomedCLIPFedMedCLIPClassifier(len(labels), labels)
    assert backbone.text_calls == [(False, False)]
    return model


class FedMedCLIPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(57)

    def algorithm(self, cls=fedmedclip):
        args = parse_args(['--alg', cls.__name__, '--device', 'cpu', '--iters', '3'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        args.client_label_names = [['gamma', 'alpha'], ['beta', 'gamma', 'alpha'], ['alpha']]
        server = make_model()
        bank = dict(zip(server.label_names, server.text_features))
        clients = [copy.deepcopy(server) for _ in range(3)]
        with patch('util.modelsel._build_text_features', side_effect=lambda names, device, **kw:
                   torch.stack([bank[name] for name in names]).clone()):
            for model, names in zip(clients, args.client_label_names):
                _set_label_space(model, names, 'cpu')
        with patch('alg.fedmedclip.modelsel', return_value=(server, clients, [.5, .5, 0.])):
            return cls(args)

    def loaders(self):
        return [DataLoader(TensorDataset(torch.randn(5, 4), torch.arange(5) % n), batch_size=4)
                for n in (2, 3)] + [None]

    def test_defaults_alias_ablation_and_invalid_model(self):
        for name in ('fedmedclip', 'fedmedclip_full', 'fedmedclip_fam_only'):
            args = parse_args(['--alg', name])
            self.assertIn(args.model, ('biomedclip_fedmedclip', 'biomedclip_fedmedclip_full'))
            self.assertEqual((args.lr, args.lr_mlp, args.weight_decay, args.fedmedclip_gamma), (5e-4, 1e-4, .02, .97))
        self.assertTrue(issubclass(fedmedclip_full, fedmedclip))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(['--alg', 'fedmedclip', '--model', 'biomedclip_lora'])
        ablation = self.algorithm(fedmedclip_fam_only)
        self.assertTrue(all(m is None for m in ablation.client_mlps))
        result = ablation.client_train(0, self.loaders()[0], 0)
        self.assertEqual(result[2]['mlp_loss'], 0.)
        self.assertEqual(result[2]['class_kl_loss'], 0.)

    def test_mask_threshold_learns_and_evaluation_never_mutates_it(self):
        layer = MaskedLinear(4, 3)
        with torch.no_grad():
            layer.weight.fill_(.2)
            layer.threshold.fill_(.05)
        optimizer = torch.optim.SGD(layer.parameters(), lr=.001)
        old = layer.threshold.detach().clone()
        layer(torch.ones(3, 4)).sum().backward()
        self.assertGreater(layer.threshold.grad.abs().sum().item(), 0.)
        optimizer.step()
        self.assertFalse(torch.equal(old, layer.threshold))
        with torch.no_grad():
            layer.threshold.fill_(10.)
        layer.eval()
        before = copy.deepcopy(layer.state_dict())
        layer(torch.ones(2, 4))
        for key, value in before.items():
            torch.testing.assert_close(layer.state_dict()[key], value, rtol=0, atol=0)
        layer.train()
        layer(torch.ones(2, 4))
        self.assertTrue((layer.threshold == 0).all())

    def test_feature_norm_matches_per_image_official_normalization(self):
        x = torch.randn(3, 7, requires_grad=True)
        expected = (x - x.mean(1, keepdim=True)) / (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        actual = FeatureInstanceNorm()(x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(FeatureInstanceNorm()(x[:1]), actual[:1])

    def test_joint_loss_and_both_gradients_match_direct_reference(self):
        similarities = torch.randn(4, 3, requires_grad=True)
        outputs = torch.randn(4, 3, requires_grad=True)
        labels = torch.tensor([2, 0, 2, 1])
        values = fedmedclip_objective(similarities, outputs, labels, 2.)
        pairs = 2. * torch.stack([similarities[:, y] for y in labels], dim=1)
        contrastive = -(F.log_softmax(pairs, dim=1).diag().mean() + F.log_softmax(pairs, dim=0).diag().mean()) / 2
        p, q = F.softmax(similarities / 2, dim=0), F.softmax(outputs / 2, dim=0)
        mutual = (p * (p.log() - q.log()) + q * (q.log() - p.log())).sum() / 6
        expected = contrastive + F.cross_entropy(outputs, labels) + .04 * mutual
        torch.testing.assert_close(values[0], expected)
        actual_grad = torch.autograd.grad(values[0], (similarities, outputs), retain_graph=True)
        expected_grad = torch.autograd.grad(expected, (similarities, outputs))
        for actual, reference in zip(actual_grad, expected_grad):
            torch.testing.assert_close(actual, reference)

    def test_entropy_fusion_is_normalized_and_confident_branch_dominates(self):
        fam = torch.tensor([[.1, 0.], [0., 0.]])
        local = torch.tensor([[0., 0.], [0., 10.]])
        probs = ensemble_probabilities(fam, local)
        self.assertGreater(probs[0, 0].item(), .99)
        self.assertGreater(probs[1, 1].item(), .99)
        torch.testing.assert_close(probs.sum(1), torch.ones(2))

    def test_real_model_class_freezes_backbone_but_both_masks_get_gradients(self):
        algorithm = self.algorithm()
        model = algorithm.client_model[0]
        before = model.fea_attn[0].threshold.detach().clone()
        result = algorithm.client_train(0, self.loaders()[0], 0)
        self.assertEqual(result[2]['trained_samples'], 4)
        self.assertEqual(result[2]['skipped_singleton_samples'], 1)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.visual.parameters()))
        self.assertTrue(all(not child.training for child in model.visual.modules()))
        self.assertFalse(torch.equal(before, model.fea_attn[0].threshold))
        for module in [model.fea_attn[0], model.fea_attn[3], algorithm.client_mlps[0].fc1]:
            self.assertIsNotNone(module.threshold.grad)

    def test_covidxr_local_classifier_dimensions_and_label_swaps(self):
        args = parse_args(['--alg', 'fedmedclip', '--dataset', 'fed_covidxr', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 5, 7, 4
        args.label_names, args.client_label_names = COVIDXR_GLOBAL_LABELS, COVIDXR_CLIENT_LABELS
        with patch('util.modelsel.BiomedCLIPFedMedCLIPClassifier', side_effect=lambda **kw: make_model(kw['label_names'])), \
                patch('util.modelsel._build_text_features', side_effect=lambda names, device, **kw:
                      F.normalize(tokenize(names), dim=-1)):
            server, clients, weights = modelsel(args, 'cpu')
            with patch('alg.fedmedclip.modelsel', return_value=(server, clients, weights)):
                algorithm = fedmedclip(args)
            self.assertEqual([m.fc4.out_features for m in algorithm.client_mlps], [len(n) for n in COVIDXR_CLIENT_LABELS])
            before = copy.deepcopy(server.state_dict())
            for cid in range(4):
                labels = torch.arange(4) % len(COVIDXR_CLIENT_LABELS[cid])
                batch = [(torch.randn(4, 4), labels), (torch.randn(1, 4), torch.tensor([0]))]
                algorithm.client_train(cid, batch, 0)
                self.assertTrue(torch.isfinite(torch.tensor(algorithm.client_eval(cid, batch))).all())
                _server_eval_for_client(args, algorithm, batch, cid)
            self.assertEqual(server.label_names, tuple(COVIDXR_GLOBAL_LABELS))
            # The class restore uses the mocked text builder; shared FAM stays exact.
            for key, value in before.items():
                if not key.startswith('text_features'):
                    torch.testing.assert_close(server.state_dict()[key], value, rtol=0, atol=0)

    def test_all_singleton_batch_is_no_update_and_no_batchnorm_error(self):
        algorithm = self.algorithm()
        before = copy.deepcopy(algorithm.client_mlps[0].state_dict())
        result = algorithm.client_train(0, [(torch.randn(1, 4), torch.tensor([0]))], 0)
        self.assertEqual(result[0], 0.)
        self.assertFalse(algorithm.optimizers[0].state)
        for key, value in before.items():
            torch.testing.assert_close(algorithm.client_mlps[0].state_dict()[key], value, rtol=0, atol=0)

    def test_codec_preserves_thresholds_and_rejects_missing_keys(self):
        state = make_model().fea_attn.state_dict()
        packet = pack_fam(state)
        restored = unpack_fam(packet, state)
        self.assertIn('0.threshold', restored)
        self.assertIn('3.threshold', restored)
        for key, value in state.items():
            torch.testing.assert_close(restored[key], value.half().float(), rtol=0, atol=0)
        without_thresholds = {key: value for key, value in state.items() if 'threshold' not in key}
        with self.assertRaises(ValueError):
            unpack_fam(pack_fam(without_thresholds), state)

    def test_compressed_aggregation_private_isolation_and_exact_byte_accounting(self):
        algorithm = self.algorithm()
        algorithm.optimizer_rounds = [0, 0, -1]
        with torch.no_grad():
            for cid, value in enumerate((.12345, .72345, float('nan'))):
                for param in algorithm.client_model[cid].fea_attn.parameters():
                    param.fill_(value)
        private = [copy.deepcopy(m.state_dict()) for m in algorithm.client_mlps]
        states = [m.fea_attn.state_dict() for m in algorithm.client_model[:2]]
        uploads = [len(pack_fam(s)) for s in states]
        expected = {key: ((states[0][key].half().float() + states[1][key].half().float()) / 2).half().float()
                    for key in states[0]}
        download = len(pack_fam(expected))
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm)
        counts = tracker.complete_round()
        self.assertEqual(counts['upload_bytes'], sum(uploads))
        self.assertEqual(counts['download_bytes'], 2 * download)
        self.assertTrue(torch.isnan(algorithm.client_model[2].fea_attn[0].weight).all())
        for key, value in expected.items():
            torch.testing.assert_close(algorithm.server_model.fea_attn.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(algorithm.client_model[0].fea_attn.state_dict()[key], value, rtol=0, atol=0)
        for model, before in zip(algorithm.client_mlps, private):
            for key, value in before.items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        own = sum(p.numel() for p in algorithm.client_model[0].parameters() if p.requires_grad)
        own += sum(p.numel() for p in algorithm.client_mlps[0].parameters())
        self.assertEqual(tracker.snapshot()['clients'][0]['trainable_params'], own)

    def test_round_reset_decay_resume_and_old_checkpoint_rejection(self):
        algorithm = self.algorithm()
        loaders = self.loaders()
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
            first = algorithm.optimizers[cid]
            algorithm.client_train(cid, loaders[cid], 0)
            self.assertIs(first, algorithm.optimizers[cid])
            self.assertTrue(all(s['step'] == 2 for s in first.state.values()))
        algorithm.server_aggre()
        tracker = CLIPEfficiencyTracker(algorithm)
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            checkpoint = str(Path(tmp) / 'run.pth')
            save_last_checkpoint(algorithm, checkpoint, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored = self.algorithm()
            new_tracker = CLIPEfficiencyTracker(restored)
            self.assertEqual(load_resume(restored, checkpoint, new_tracker)['start_iter'], 1)
            for active in (algorithm, restored):
                for cid in (0, 1):
                    active.client_train(cid, loaders[cid], 1)
                    self.assertAlmostEqual(active.optimizers[cid].param_groups[0]['lr'], 5e-4 * .97)
                    self.assertAlmostEqual(active.optimizers[cid].param_groups[1]['lr'], 1e-4 * .97)
                    self.assertTrue(all(s['step'] == 1 for s in active.optimizers[cid].state.values()))
                active.server_aggre()
            for key, value in algorithm.server_model.state_dict().items():
                torch.testing.assert_close(restored.server_model.state_dict()[key], value, rtol=0, atol=0)
            for left, right in zip(algorithm.client_mlps, restored.client_mlps):
                for key, value in left.state_dict().items():
                    torch.testing.assert_close(right.state_dict()[key], value, rtol=0, atol=0)
            self.assertEqual(tracker.complete_round(), new_tracker.complete_round())
            old = Path(tmp) / 'run_last.pth'
            checkpoint_state = torch.load(old, weights_only=False)
            del checkpoint_state['experiment_metadata']['identity']['clip_fedmedclip_recipe']
            checkpoint_state['experiment_fingerprint'] = _metadata_fingerprint(checkpoint_state['experiment_metadata'])
            torch.save(checkpoint_state, old)
            self.assertIsNone(load_resume(self.algorithm(), checkpoint))

    def test_records_private_parameters_objective_and_shared_protocol(self):
        algorithm = self.algorithm()
        train = self.loaders()
        algorithm.attach_train_loaders(train)
        algorithm.attach_eval_loaders(train, train)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'run.pth')
            write_run_config(algorithm.args, algorithm, [train] * 3, path, CLIPEfficiencyTracker(algorithm))
            data = json.loads((Path(tmp) / 'run_config.json').read_text())
            trained = algorithm.client_train(0, train[0], 0)
            record_training(path, 1, 0, 1, trained[0], .1, 5, components=trained[2])
            refresh_curves(path)
            self.assertTrue((Path(tmp) / 'run_training_loss.png').is_file())
            self.assertTrue((Path(tmp) / 'run_training_components.png').is_file())
        self.assertIn('0.04', data['objective'])
        self.assertEqual(data['class_prompt_template'], 'a picture of a {name}')
        self.assertIn('fc1.threshold', data['private_classifier_parameters'][0])


if __name__ == '__main__':
    unittest.main()
