"""Selective Layer FT: original-block scope, selection, SGD and sparse aggregation."""
import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from alg.CLIP.lastkblocks import lastkblocks
from main_leave_one_out import parse_args, run_single_experiment
from network.CLIP.models import BiomedCLIPLastKBlocksClassifier
from tests.test_clip_fedclip import tokenize
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.recording import write_run_config, record_algorithm_round
from util.clip.evaluation import load_resume, save_last_checkpoint, _metadata_fingerprint, _server_eval_for_client
from util.common.layer_selection import choose_layers


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.attn = nn.Linear(4, 4)
        self.mlp = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))

    def forward(self, x):
        return x + self.attn(self.norm(x)) + self.mlp(x)


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Module()
        self.trunk.patch_embed = nn.Linear(4, 4)
        self.trunk.pos_embed = nn.Parameter(torch.randn(4))
        self.trunk.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.trunk.norm = nn.LayerNorm(4)
        self.head = nn.Linear(4, 4)

    def forward(self, x):
        x = self.trunk.patch_embed(x) + self.trunk.pos_embed
        for block in self.trunk.blocks:
            x = block(x)
        return self.head(self.trunk.norm(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = Visual()
        self.text = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.9))
        self.logit_scale = nn.Parameter(torch.tensor(.7))
        self.text_calls = []

    def encode_text(self, x):
        self.text_calls.append((self.text.training, torch.is_grad_enabled()))
        return self.text(x)


def model(k=1):
    backbone = Backbone()
    with patch('network.CLIP.models.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.CLIP.models.open_clip.get_tokenizer', return_value=tokenize):
        result = BiomedCLIPLastKBlocksClassifier(3, k, ['alpha', 'beta', 'gamma'])
    assert backbone.text_calls == [(False, False)]
    assert all(not p.requires_grad for p in backbone.text.parameters())
    return result


class SelectiveLayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)

    @staticmethod
    def loaders():
        return [DataLoader(TensorDataset(torch.randn(n, 4), torch.arange(n) % 3), batch_size=2)
                for n in (4, 6)] + [None]

    def algorithm(self, **kwargs):
        args = parse_args(['--alg', 'lastkblocks', '--device', 'cpu'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        for key, value in kwargs.items():
            setattr(args, key, value)
        server = model(args.last_k)
        clients = [copy.deepcopy(server) for _ in range(3)]
        with patch('alg.CLIP.lastkblocks.modelsel', return_value=(server, clients, [.5, .5, 0.])):
            algorithm = lastkblocks(args)
        loaders = self.loaders()
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def test_defaults_and_legacy_budget_alias(self):
        args = parse_args(['--alg', 'lastkblocks'])
        self.assertEqual((args.model, args.lr, args.weight_decay, args.last_k), ('biomedclip_lastkblocks', .01, 0., 1))
        self.assertEqual((args.sel_balance, args.sel_gap, args.sel_batch), (10., 1, -1))
        self.assertEqual((args.batch, args.wk_iters, args.iters), (32, 1, 200))
        self.assertEqual(parse_args(['--alg', 'lastkblocks', '--last_k', '2']).last_k, 2)
        for flags in (['--model', 'biomedclip_lora'], ['--sel_layers', '0'],
                      ['--sel_balance', '-1'], ['--sel_gap', '0'], ['--weight_decay', '.01']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--alg', 'lastkblocks', *flags])

    def test_scope_includes_block_norms_and_freezes_everything_else(self):
        m = model()
        m.select_blocks([0, 2])
        for name, p in m.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith(('visual.trunk.blocks.0.', 'visual.trunk.blocks.2.')))
        before = copy.deepcopy(m.state_dict())
        m.train()
        F.cross_entropy(m(torch.randn(5, 4)), torch.tensor([0, 1, 2, 1, 0])).backward()
        self.assertGreater(m.visual.trunk.blocks[0].norm.weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(m.visual.head.weight.grad)
        self.assertIsNone(m.visual.trunk.patch_embed.weight.grad)
        self.assertFalse(m.visual.trunk.norm.training)
        for name, value in before.items():
            torch.testing.assert_close(value, m.state_dict()[name], rtol=0, atol=0)

    def test_selection_matches_exhaustive_official_binary_objective(self):
        scores = np.array([[5., 0., .1], [.2, 4., 3.]])
        chosen = choose_layers(scores, [1, 1], 10.)
        self.assertEqual(chosen, [[0], [0]])
        def objective(mask):
            return (mask * scores).sum() - 10. * np.square(mask[0] - mask[1]).sum()
        feasible = [np.array(x).reshape(2, 3) for x in itertools.product((0, 1), repeat=6)
                    if sum(x[:3]) <= 1 and sum(x[3:]) <= 1]
        mask = np.zeros_like(scores)
        for cid, layers in enumerate(chosen):
            mask[cid, layers] = 1
        self.assertEqual(objective(mask), max(map(objective, feasible)))
        self.assertEqual(choose_layers(scores, [1, 1], 0.), [[0], [1]])
        filled = choose_layers(np.zeros((2, 4)), [1, 3], 10.)
        self.assertEqual([len(x) for x in filled], [1, 3])

    def test_probe_uses_independent_batch_gradients_without_parameter_changes(self):
        algorithm, loaders = self.algorithm()
        m = algorithm.client_model[0]
        before = copy.deepcopy(m.state_dict())
        reference = copy.deepcopy(m)
        reference.select_blocks(range(4))
        reference.train()
        expected = torch.zeros(4)
        for x, y in loaders[0]:
            reference.zero_grad(set_to_none=True)
            F.cross_entropy(reference(x), y).backward()
            for idx, block in enumerate(reference.visual.trunk.blocks):
                expected[idx] += sum(p.grad.square().sum() for p in block.parameters())
        actual, stats = algorithm._probe(0, loaders[0])
        torch.testing.assert_close(torch.tensor(actual), expected)
        self.assertEqual(stats, {'batches': 2, 'samples': 4})
        self.assertEqual(m.selected_blocks, (0,))
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        for name, value in before.items():
            torch.testing.assert_close(value, m.state_dict()[name], rtol=0, atol=0)

    def test_local_sgd_really_steps_between_batches(self):
        algorithm, loaders = self.algorithm(sel_balance=0.)
        algorithm.prepare_round(0, loaders)
        actual = algorithm.client_model[0]
        expected = copy.deepcopy(actual)
        expected.train()
        optimizer = torch.optim.SGD([p for p in expected.parameters() if p.requires_grad], lr=.01)
        original = copy.deepcopy(actual.state_dict())
        for x, y in loaders[0]:
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(expected(x), y).backward()
            optimizer.step()
        algorithm.client_train(0, loaders[0], 0)
        any_changed = False
        for name, param in actual.named_parameters():
            torch.testing.assert_close(param, expected.state_dict()[name], rtol=0, atol=0)
            if param.requires_grad:
                any_changed |= not torch.equal(param, original[name])
            else:
                torch.testing.assert_close(param, original[name], rtol=0, atol=0)
        self.assertTrue(any_changed)
        self.assertEqual(algorithm.optimizers[0].param_groups[0]['momentum'], 0.)

    def test_layerwise_weighting_union_broadcast_and_heldout_isolation(self):
        algorithm, _ = self.algorithm(last_k=2)
        algorithm.selected = [[0, 1], [1, 2], []]
        algorithm.prepared_round = algorithm.last_selection_round = 0
        algorithm.trained_rounds = [0, 0, -1]
        old = copy.deepcopy(algorithm.server_model.state_dict())
        with torch.no_grad():
            for cid, value in enumerate((2., 6., float('nan'))):
                for p in algorithm.client_model[cid].visual.trunk.blocks.parameters():
                    p.fill_(value)
        for cid in (0, 1):
            # Unselected blocks begin at global parameters in actual training.
            for k in set(range(4)) - set(algorithm.selected[cid]):
                for name in algorithm.block_names[k]:
                    dict(algorithm.client_model[cid].named_parameters())[name].data.copy_(old[name])
            algorithm.client_model[cid].select_blocks(algorithm.selected[cid])
        algorithm.server_aggre()
        expected = {0: 2., 1: (2 * 4 + 6 * 6) / 10, 2: 6.}
        for k, value in expected.items():
            for name in algorithm.block_names[k]:
                torch.testing.assert_close(algorithm.server_model.state_dict()[name], torch.full_like(old[name], value))
                for cid in (0, 1):
                    torch.testing.assert_close(algorithm.client_model[cid].state_dict()[name], algorithm.server_model.state_dict()[name])
        for name, value in old.items():
            if not any(name in algorithm.block_names[k] for k in expected):
                torch.testing.assert_close(algorithm.server_model.state_dict()[name], value, rtol=0, atol=0)
        self.assertTrue(torch.isnan(next(algorithm.client_model[2].visual.trunk.blocks.parameters())).all())
        tracker = CLIPEfficiencyTracker(algorithm)
        counts = tracker.complete_round()
        one = sum(p.numel() * p.element_size() for p in algorithm.server_model.visual.trunk.blocks[0].parameters())
        self.assertEqual(counts['upload_bytes'], 2 * (2 * one + 4 * 4))
        self.assertEqual(counts['download_bytes'], 2 * (3 * one + 2 * 8))

    def test_selection_interval_and_probe_memory_brackets(self):
        algorithm, loaders = self.algorithm(sel_gap=2, sel_batch=1)
        tracker = CLIPEfficiencyTracker(algorithm)
        with patch.object(tracker, 'track_client_cuda', wraps=tracker.track_client_cuda) as brackets:
            algorithm.prepare_round(0, loaders, tracker)
            self.assertEqual(brackets.call_count, 2)
        self.assertEqual([v['batches'] for v in algorithm.probe_stats.values()], [1, 1])
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        previous = copy.deepcopy(algorithm.selected)
        with patch.object(algorithm, '_probe', side_effect=AssertionError('must reuse selections')):
            algorithm.prepare_round(1, loaders)
        self.assertEqual(algorithm.selected, previous)
        self.assertFalse(algorithm.probe_stats)

    def test_post_broadcast_global_personalized_equality_and_label_restore(self):
        algorithm, loaders = self.algorithm()
        algorithm.prepare_round(0, loaders)
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        for cid in (0, 1):
            self.assertEqual(algorithm.server_eval(loaders[cid]), algorithm.client_eval(cid, loaders[cid]))
        before = copy.deepcopy(algorithm.server_model.state_dict())
        names = ['beta', 'alpha']
        bank = dict(zip(algorithm.server_model.label_names, algorithm.server_model.text_features))
        algorithm.args.client_label_names = [names, names, ['gamma']]
        data = DataLoader(TensorDataset(torch.randn(2, 4), torch.tensor([0, 1])), batch_size=2)
        with patch('util.clip.model_selection._build_text_features', side_effect=lambda labels, device, **kw: torch.stack([bank[n] for n in labels])):
            _server_eval_for_client(algorithm.args, algorithm, data, 0)
        for name, value in before.items():
            torch.testing.assert_close(algorithm.server_model.state_dict()[name], value, rtol=0, atol=0)

    def test_resume_restores_selection_sgd_schedule_and_communication(self):
        algorithm, loaders = self.algorithm(sel_lr_decay=.5, sel_gap=2)
        tracker = CLIPEfficiencyTracker(algorithm)
        algorithm.prepare_round(0, loaders, tracker)
        for cid in (0, 1):
            algorithm.client_train(cid, loaders[cid], 0)
        algorithm.server_aggre()
        tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(tmp) / 'run.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, _ = self.algorithm(sel_lr_decay=.5, sel_gap=2)
            new_tracker = CLIPEfficiencyTracker(restored)
            self.assertEqual(load_resume(restored, path, new_tracker)['start_iter'], 1)
            self.assertEqual(restored.selected, algorithm.selected)
            for active in (algorithm, restored):
                active.prepare_round(1, loaders)
                for cid in (0, 1):
                    active.client_train(cid, loaders[cid], 1)
                    self.assertEqual(active.optimizers[cid].param_groups[0]['lr'], .005)
                active.server_aggre()
            for name, value in algorithm.server_model.state_dict().items():
                torch.testing.assert_close(restored.server_model.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual(tracker.complete_round(), new_tracker.complete_round())
            old = Path(tmp) / 'run_last.pth'
            state = torch.load(old, weights_only=False)
            del state['experiment_metadata']['identity']['clip_selective_layer_recipe']
            state['experiment_fingerprint'] = _metadata_fingerprint(state['experiment_metadata'])
            torch.save(state, old)
            self.assertIsNone(load_resume(restored, path))

    def test_actual_entry_runs_selection_and_records_it_before_evaluation(self):
        algorithm, loaders = self.algorithm(iters=1, record_details=True, sel_batch=1)
        args = algorithm.args
        args.unseen_data = loaders[0]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args.save_path = tmp
            with patch('main_leave_one_out.get_data', return_value=lambda _: (loaders, loaders, loaders)), \
                    patch('main_leave_one_out.algs.get_algorithm_class', return_value=lambda _: algorithm):
                result = run_single_experiment(args, 2)
            records = list(Path(tmp).glob('*_algorithm_rounds.jsonl'))
            self.assertEqual(len(records), 1)
            record = json.loads(records[0].read_text())
            self.assertEqual(record['round'], 1)
            self.assertEqual(set(record['probe']), {'0', '1'})
            self.assertEqual(record['budgets'], [1, 1, 1])
            self.assertEqual(record['selected_blocks'][2], [])
            self.assertTrue(list(Path(tmp).glob('*_training_components.png')))
            self.assertTrue(list(Path(tmp).glob('*_last.pth')))


if __name__ == '__main__':
    unittest.main()
