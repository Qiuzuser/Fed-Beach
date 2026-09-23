"""Original-block FedSelect, official-function parity, lifecycle and protocol."""
import contextlib
import copy
import importlib.util
import io
import json
from collections import OrderedDict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alg.fedselect import fedselect, _MaskLocalAltSGD, _local_alt, _get_mask_from_delta, _fedselect_communication
from main_leave_one_out import parse_args, run_single_experiment
from network.models import BiomedCLIPFedSelectClassifier
from tests.test_clip_selective_layer import Backbone
from tests.test_clip_fedclip import tokenize
from util.clip_efficiency import CLIPEfficiencyTracker
from util.evalandprint import load_resume, save_last_checkpoint, _metadata_fingerprint, _server_eval_for_client

OFFICIAL = Path('/data/zlh/code/CLIP/fedselect')


def reference(relative):
    path = OFFICIAL / relative
    spec = importlib.util.spec_from_file_location('reference_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model():
    backbone = Backbone()
    with patch('network.models.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.models.open_clip.get_tokenizer', return_value=tokenize):
        result = BiomedCLIPFedSelectClassifier(3, ['alpha', 'beta', 'gamma'])
    assert backbone.text_calls == [(False, False)]
    assert all(not p.requires_grad for p in backbone.text.parameters())
    return result


class FedSelectTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(79)

    def algorithm(self, **kwargs):
        args = parse_args(['--alg', 'fedselect', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        for k, v in kwargs.items():
            setattr(args, k, v)
        server = model()
        clients = [copy.deepcopy(server) for _ in range(3)]
        with patch('alg.fedselect.modelsel', return_value=(server, clients, [.5, .5, 0])):
            algorithm = fedselect(args)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 3), batch_size=2)
                   for n in (4, 6)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    @staticmethod
    def round(algorithm, loaders, tracker=None):
        idx = algorithm.completed_rounds
        algorithm.prepare_round(idx, loaders, tracker)
        for cid in algorithm.visible:
            algorithm.client_train(cid, loaders[cid], idx)
        algorithm.server_aggre()
        if tracker is not None:
            tracker.complete_round()

    def test_defaults_and_reject_wrong_scope_or_silent_budget_multiplier(self):
        args = parse_args(['--alg', 'fedselect'])
        self.assertEqual((args.model, args.lr, args.weight_decay), ('biomedclip_fedselect', .05, 0.))
        self.assertEqual((args.la_epochs, args.prune_percent, args.prune_target, args.lth_epoch_iters), (1, 25, 80, 3))
        self.assertFalse(args.fedselect_clip_grad)
        for flags in (['--model', 'biomedclip_lora'], ['--wk_iters', '2'], ['--la_epochs', '0'],
                      ['--weight_decay', '.1'], ['--prune_percent', 'nan'], ['--lth_epoch_iters', '0']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--alg', 'fedselect', *flags])

    def test_scope_includes_original_block_norms_without_adapter_or_text_dropout(self):
        m = model()
        self.assertFalse(hasattr(m, 'adapter'))
        for name, p in m.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith('visual.trunk.blocks.'), name)
        m.train()
        self.assertFalse(m.visual.training)
        self.assertTrue(all(b.training for b in m.visual.trunk.blocks))
        before = copy.deepcopy(m.state_dict())
        optimizer = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=.01)
        nn.CrossEntropyLoss()(m(torch.randn(3, 4)), torch.tensor([0, 1, 2])).backward()
        optimizer.step()
        changed = [n for n, p in m.named_parameters() if not torch.equal(before[n], p)]
        self.assertTrue(any('.norm.' in n for n in changed))
        self.assertTrue(all(n.startswith('visual.trunk.blocks.') for n in changed))
        torch.testing.assert_close(m.text_features, before['text_features'], rtol=0, atol=0)

    @unittest.skipUnless(OFFICIAL.exists(), 'local official source not installed')
    def test_local_alt_matches_official_optimizer_two_passes_and_clipping(self):
        ref = reference('pflopt/optimizers.py')
        for clip in (False, True):
            actual = nn.Linear(4, 3)
            expected = copy.deepcopy(actual)
            masks = OrderedDict((n, torch.arange(p.numel()).reshape(p.shape) % 2)
                                for n, p in actual.named_parameters())
            opt = _MaskLocalAltSGD(actual.parameters(), masks, lr=.05)
            ref_opt = ref.MaskLocalAltSGD(expected.parameters(), masks, lr=.05)
            data = [(torch.randn(2, 4), torch.tensor([0, 1])) for _ in range(3)]
            phases = []
            step = opt.step
            def record_step():
                phases.append(opt._toggle)
                return step()
            with patch.object(opt, 'step', side_effect=record_step):
                loss = _local_alt(actual, nn.CrossEntropyLoss(), opt, data, 'cpu', clip_grad_norm=clip)
            expected_loss = ref.local_alt(expected, nn.CrossEntropyLoss(), ref_opt, data, 'cpu', clip_grad_norm=clip)
            self.assertEqual(phases, [True] * 3 + [False] * 3)
            self.assertAlmostEqual(loss, expected_loss, places=7)
            for a, e in zip(actual.parameters(), expected.parameters()):
                torch.testing.assert_close(a, e, rtol=0, atol=0)

    def test_missing_gradient_keeps_mask_alignment(self):
        a, b = nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(3))
        opt = _MaskLocalAltSGD([a, b], OrderedDict(a=torch.zeros(3), b=torch.ones(3)), lr=.05)
        b.grad = torch.ones(3)
        opt.step()
        torch.testing.assert_close(a, torch.ones(3))
        torch.testing.assert_close(b, torch.full((3,), .95))

    @unittest.skipUnless(OFFICIAL.exists(), 'local official source not installed')
    def test_delta_selection_matches_official_ties_soft_bound_and_shared_biases(self):
        ref = reference('lottery_ticket.py')
        previous = OrderedDict([('fc.weight', torch.zeros(4, 5)), ('fc.bias', torch.zeros(4))])
        current = OrderedDict([('fc.weight', torch.arange(20.).reshape(4, 5)), ('fc.bias', torch.ones(4))])
        masks = OrderedDict((n, torch.zeros_like(t)) for n, t in previous.items())
        for _ in range(8):
            with patch('torch.cuda.is_available', return_value=False), contextlib.redirect_stdout(io.StringIO()):
                expected = ref.get_mask_from_delta(.25, current, previous, masks, bound=.8, invert=True)
            actual = _get_mask_from_delta(.25, current, previous, masks, bound=.8, invert=True)
            for name in masks:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
            masks = actual
        self.assertGreaterEqual(masks['fc.weight'].sum().item() / 20, .8)
        self.assertEqual(masks['fc.bias'].sum().item(), 0)
        almost = {'fc.weight': torch.tensor([1] * 12 + [0] * 4, dtype=torch.bool)}
        overshot = _get_mask_from_delta(.25, {'fc.weight': torch.arange(16.)},
                                        {'fc.weight': torch.zeros(16)}, almost)
        self.assertGreater(overshot['fc.weight'].float().mean().item(), .8)
        zeros = OrderedDict((n, torch.zeros_like(t)) for n, t in previous.items())
        tied = _get_mask_from_delta(.25, previous, previous, zeros, bound=.8)
        self.assertTrue(tied['fc.weight'].bool().all())
        tiny = {'fc.weight': torch.ones(1)}
        self.assertTrue(_get_mask_from_delta(.25, tiny, {'fc.weight': torch.zeros(1)},
                                             {'fc.weight': torch.zeros(1, dtype=torch.bool)})['fc.weight'].item())

    @unittest.skipUnless(OFFICIAL.exists(), 'local official source not installed')
    def test_masked_aggregation_matches_official_and_excludes_heldout_nan(self):
        ref = reference('broadcast.py')
        server = nn.Linear(3, 1)
        clients = [copy.deepcopy(server) for _ in range(3)]
        masks = [OrderedDict(weight=torch.tensor([[0, 1, 1]]), bias=torch.zeros(1)),
                 OrderedDict(weight=torch.tensor([[0, 0, 1]]), bias=torch.zeros(1)), OrderedDict()]
        with torch.no_grad():
            for c, value in zip(clients, (2., 6., float('nan'))):
                for p in c.parameters():
                    p.fill_(value)
        summed, counts = OrderedDict(), OrderedDict()
        for c, m in zip(clients[:2], masks[:2]):
            summed = ref.add_server_weights(summed, c.state_dict(), m)
            counts = ref.add_masks(counts, m)
        expected = ref.div_server_weights(summed, counts)
        expected_clients = [ref.broadcast_server_to_client_initialization(expected, m, copy.deepcopy(c.state_dict()))
                            for c, m in zip(clients[:2], masks[:2])]
        _fedselect_communication(server, clients, masks, [.5, .5, 0])
        for name, p in server.named_parameters():
            torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
            for c, e in zip(clients[:2], expected_clients):
                torch.testing.assert_close(dict(c.named_parameters())[name], e[name], rtol=0, atol=0)
        self.assertEqual(server.weight[0, 2].item(), 0.)
        self.assertTrue(torch.isnan(clients[2].weight).all())

    def test_round_four_mask_used_next_round_and_private_values_survive_broadcast(self):
        algorithm, loaders = self.algorithm()
        old_optimizer = algorithm.optimizers[0]
        for _ in range(3):
            self.round(algorithm, loaders)
            self.assertEqual(algorithm._mask_counts(algorithm.client_masks[0])['private'], 0)
        self.assertIsNot(algorithm.optimizers[0], old_optimizer)
        algorithm.prepare_round(3, loaders)
        for cid in algorithm.visible:
            algorithm.client_train(cid, loaders[cid], 3)
        self.assertGreater(algorithm._mask_counts(algorithm.client_masks[0])['private'], 0)
        self.assertEqual(algorithm._mask_counts(algorithm.client_masks_for_agg[0])['private'], 0)
        algorithm.server_aggre()
        algorithm.prepare_round(4, loaders)
        for cid in algorithm.visible:
            algorithm.client_train(cid, loaders[cid], 4)
        personal = [copy.deepcopy(m.state_dict()) for m in algorithm.client_model]
        frozen = copy.deepcopy(algorithm.server_model.state_dict())
        algorithm.server_aggre()
        for cid in algorithm.visible:
            for name, mask in algorithm.client_masks_for_agg[cid].items():
                torch.testing.assert_close(algorithm.client_model[cid].state_dict()[name][mask],
                                           personal[cid][name][mask], rtol=0, atol=0)
        for name, p in algorithm.server_model.state_dict().items():
            if name not in algorithm.names:
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        self.assertEqual(algorithm.client_masks[2], {})

    def test_counts_cover_shared_and_private_and_sparse_payload_includes_bool_masks(self):
        algorithm, loaders = self.algorithm()
        name = algorithm.names[0]
        algorithm.client_masks[0][name].view(-1)[::2] = True
        tracker = CLIPEfficiencyTracker(algorithm)
        self.round(algorithm, loaders, tracker)
        snapshot = tracker.snapshot()
        total = sum(p.numel() for p in algorithm.client_model[0].parameters() if p.requires_grad)
        self.assertEqual(snapshot['overall']['deployed_trainable_params'], total)
        masks = algorithm.client_masks_for_agg[0]
        shared = sum(m.numel() - m.sum().item() for m in masks.values())
        self.assertEqual(algorithm.last_payload_bytes[0], dict(upload=4 * shared + total, download=4 * shared))
        self.assertEqual(algorithm.client_weight, [.5, .5, 0.])  # Unequal dataset sizes still equal contributions.
        self.assertEqual(algorithm.last_local_stats[0]['trained_samples'], 8)
        self.assertEqual(algorithm.last_local_stats[1]['trained_samples'], 12)

    def test_resume_after_promotion_restores_masks_reference_weights_and_optimizer_phase(self):
        algorithm, loaders = self.algorithm()
        tracker = CLIPEfficiencyTracker(algorithm)
        for _ in range(4):
            self.round(algorithm, loaders, tracker)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(tmp) / 'run.pth')
            save_last_checkpoint(algorithm, path, 4, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, _ = self.algorithm()
            restored_tracker = CLIPEfficiencyTracker(restored)
            self.assertEqual(load_resume(restored, path, restored_tracker)['start_iter'], 4)
            for active, tr in ((algorithm, tracker), (restored, restored_tracker)):
                for _ in range(3):
                    self.round(active, loaders, tr)
            for expected_model, actual_model in zip([algorithm.server_model, *algorithm.client_model],
                                                    [restored.server_model, *restored.client_model]):
                for n, p in expected_model.state_dict().items():
                    torch.testing.assert_close(actual_model.state_dict()[n], p, rtol=0, atol=0)
            for cid in algorithm.visible:
                for name in algorithm.names:
                    torch.testing.assert_close(restored.client_masks[cid][name], algorithm.client_masks[cid][name])
                    torch.testing.assert_close(restored.client_sd_prev[cid][name], algorithm.client_sd_prev[cid][name])
            self.assertEqual(tracker.snapshot(), restored_tracker.snapshot())
            saved = Path(tmp) / 'run_last.pth'
            state = torch.load(saved, weights_only=False)
            del state['experiment_metadata']['identity']['clip_fedselect_recipe']
            state['experiment_fingerprint'] = _metadata_fingerprint(state['experiment_metadata'])
            torch.save(state, saved)
            self.assertIsNone(load_resume(restored, path))

    def test_server_client_class_switch_does_not_change_masks_or_backbone(self):
        algorithm, loaders = self.algorithm()
        self.round(algorithm, loaders)
        before = copy.deepcopy(algorithm.server_model.state_dict())
        bank = dict(zip(algorithm.server_model.label_names, algorithm.server_model.text_features))
        names = ['beta', 'alpha']
        algorithm.args.client_label_names = [names, names, ['gamma']]
        data = DataLoader(TensorDataset(torch.randn(2, 4), torch.tensor([0, 1])), batch_size=2)
        with patch('util.modelsel._build_text_features', side_effect=lambda labels, device, **kw: torch.stack([bank[n] for n in labels])):
            _server_eval_for_client(algorithm.args, algorithm, data, 0)
        for name, value in before.items():
            torch.testing.assert_close(algorithm.server_model.state_dict()[name], value, rtol=0, atol=0)

    def test_real_entry_saves_phase_losses_mask_records_and_checkpoints(self):
        algorithm, loaders = self.algorithm(iters=1, record_details=True)
        args = algorithm.args
        args.unseen_data = loaders[0]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args.save_path = tmp
            with patch('main_leave_one_out.get_data', return_value=lambda _: (loaders, loaders, loaders)), \
                    patch('main_leave_one_out.algs.get_algorithm_class', return_value=lambda _: algorithm):
                run_single_experiment(args, 2)
            record = json.loads(next(Path(tmp).glob('*_algorithm_rounds.jsonl')).read_text())
            self.assertEqual(record['local']['0']['data_passes'], 2)
            self.assertEqual(record['masks_used'][2]['total'], 0)
            config = json.loads(next(Path(tmp).glob('*_config.json')).read_text())
            self.assertEqual(config['actual_training_data_passes_per_round'], 2)
            report = next(Path(tmp).glob('*_result.txt')).read_text()
            self.assertIn('Actual training data passes per round: 2', report)
            self.assertIn('all-private coordinates zero', report)
            self.assertTrue(list(Path(tmp).glob('*_training_components.png')))
            self.assertTrue(list(Path(tmp).glob('*_last.pth')))


if __name__ == '__main__':
    unittest.main()
