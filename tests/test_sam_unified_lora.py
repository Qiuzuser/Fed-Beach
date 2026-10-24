"""Unified SAM loss, objective selection, private state and persistent Adam."""
import contextlib
import copy
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.algs_sam import get_algorithm_class
from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedsalora_sam import FedSALoRASAM, is_private
from network.SAM import sam_seg
from network.SAM.sam_lora import inject_sam_lora, decoder_attentions
from network.SAM.sam_pego import inject_sam_pego, PEGOQVLinear, PEGOProjection
from tests.test_sam_components import tiny_dataset
from tests.test_sam_fedsav2 import TinyLoRASegmenter, assert_nested
from tests.test_sam_main import fake_loaders, read_jsonl
from tools.sam import summarize_sam
from util.sam.metrics import weighted_bce_loss
from util.sam.protocol import apply_selection, selection_metric, LORA_METHODS

ROOT = Path(__file__).resolve().parents[1]


def args_for(algorithm, *extra):
    return main_sam.parse_args(['--alg', algorithm, '--recipe', 'unified', '--device', 'cpu',
                                '--num_workers', '0', '--eval_every', '1', '--batch', '2', *extra])


def make_toy_method(algorithm):
    args = args_for(algorithm)
    cls = get_algorithm_class(algorithm)
    torch.manual_seed(13)
    with patch.object(cls, 'build_model', lambda self, args: TinyLoRASegmenter()):
        return cls(args, {0: 2, 1: 4})


def zero_penalties(model):
    zero = model.adapter.lora_A.sum() * 0
    return zero, zero


class UnifiedRecipeTests(unittest.TestCase):
    def test_loss_is_exact_weighted_bce_without_dice(self):
        logits = torch.tensor([[[[.3, -.7], [1.2, 0.]]]], requires_grad=True)
        labels = torch.tensor([[[[1., 0.], [0., 1.]]]])
        expected = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(2.))
        torch.testing.assert_close(weighted_bce_loss(logits, labels), expected, rtol=0, atol=0)
        for algorithm in ('fedavg_sam', 'fedavglora_sam', 'fedsalora_sam', 'fedavgadapter_sam',
                          'fedavglateft_sam', 'fedcac_sam', 'fedomg_sam', 'feddgga_sam', 'ditto_sam'):
            cls = get_algorithm_class(algorithm)
            method = cls.__new__(cls)
            method.args = args_for(algorithm)
            torch.testing.assert_close(method.training_loss(logits, labels), expected)

    def test_selected_metric_uses_direction_not_test_scores_or_balanced_mean(self):
        metrics = dict(G_val=.8, P_val=.9, A_G=0., A_P=1., A_U=999., O_bar=500.)
        for algorithm, key in [('fedavglora_sam', 'G_val'), ('fedsalora_sam', 'P_val'),
                               ('fedpego_sam', 'G_val')]:
            args = args_for(algorithm)
            result = apply_selection(metrics, args)
            self.assertEqual(result['X_val'], metrics[key])
            self.assertEqual(result['selection_metric'], key)
            self.assertAlmostEqual(result['balanced_val'], .85)
        # A rising diagnostic mean must not override a falling G score.
        first = apply_selection(dict(metrics, G_val=.8, P_val=.2), args_for('fedavglora_sam'))
        second = apply_selection(dict(metrics, G_val=.7, P_val=.9), args_for('fedavglora_sam'))
        self.assertLess(first['balanced_val'], second['balanced_val'])
        self.assertGreater(first['X_val'], second['X_val'])

    def test_unified_defaults_and_old_checkpoint_identity_are_distinct(self):
        for algorithm in LORA_METHODS:
            args = args_for(algorithm)
            self.assertEqual((args.lr, args.weight_decay, args.lora_dropout), (1e-4, 0., 0.))
            self.assertEqual((args.warmup_ratio, args.max_grad_norm), (0., 0.))
            legacy = main_sam.parse_args(['--alg', algorithm])
            self.assertNotEqual(main_sam.experiment_fingerprint(args, 0),
                                main_sam.experiment_fingerprint(legacy, 0))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            args_for('fedsalora_sam', '--fedsa_global_head', 'mean')

    def test_paired_initialization_and_real_single_channel_parameter_budget(self):
        snapshots = []
        for algorithm in LORA_METHODS:
            torch.manual_seed(0)
            model = sam_seg.SAMSegmenter(None, num_classes=1)
            if algorithm == 'fedpego_sam':
                inject_sam_pego(model, 4, 4)
            else:
                inject_sam_lora(model, 16, 16, independent_dropout=algorithm == 'fedsalora_sam')
            count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(count, 684037)
            self.assertTrue(all('.lora_' in n or n.startswith('head.')
                                for n, p in model.named_parameters() if p.requires_grad))
            factors = []
            for block in model.image_encoder.blocks:
                qkv = block.attn.qkv
                if isinstance(qkv, PEGOQVLinear):
                    factors.extend(torch.cat(tuple(g.lora_A)).detach().clone()
                                   for g in (qkv.adapter_q, qkv.adapter_v))
                else:
                    factors.extend([qkv.lora_A_q.detach().clone(), qkv.lora_A_v.detach().clone()])
            for attn in decoder_attentions(model.mask_decoder):
                for proj in (attn.q_proj, attn.v_proj):
                    a = torch.cat(tuple(proj.adapter.lora_A)) if isinstance(proj, PEGOProjection) else proj.lora_A
                    factors.append(a.detach().clone())
            self.assertEqual(len(factors), 38)
            self.assertTrue(all(torch.count_nonzero(p) == 0 for n, p in model.named_parameters() if '.lora_B' in n))
            snapshots.append((factors, copy.deepcopy(model.head.state_dict())))
            del model
            gc.collect()
        for snapshot in snapshots[1:]:
            assert_nested(self, snapshots[0], snapshot)


class PersistentAdamTests(unittest.TestCase):
    def test_client_updates_match_independent_adam_instances_across_broadcasts(self):
        loaders = {c: DataLoader(tiny_dataset(n, seed=31+c), batch_size=2, shuffle=False)
                   for c, n in {0: 2, 1: 4}.items()}
        for algorithm in LORA_METHODS:
            with self.subTest(algorithm=algorithm), patch('alg.SAM.fedpego_sam.sam_pego_penalties', zero_penalties):
                method = make_toy_method(algorithm)
                refs = {c: copy.deepcopy(method.model) for c in loaders}
                optimizers = {c: torch.optim.Adam([p for p in refs[c].parameters() if p.requires_grad],
                                                lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=0)
                              for c in loaders}
                global_state = copy.deepcopy(method.global_state)
                for round_idx in range(3):
                    updates = {}
                    for c, loader in loaders.items():
                        named = dict(refs[c].named_parameters())
                        with torch.no_grad():
                            for n, value in global_state.items():
                                named[n].copy_(value)
                        for images, labels in loader:
                            optimizers[c].zero_grad()
                            loss = F.binary_cross_entropy_with_logits(refs[c](images), labels,
                                                                      pos_weight=torch.tensor(2.))
                            loss.backward()
                            optimizers[c].step()
                        updates[c] = {n: p.detach().clone() for n, p in named.items() if p.requires_grad}
                        before_other = copy.deepcopy(method.optimizer_states.get(1-c))
                        method.client_train(c, loader, round_idx)
                        assert_nested(self, before_other, method.optimizer_states.get(1-c))
                        assert_nested(self, optimizers[c].state_dict(), method.optimizer_states[c])
                        for n, value in updates[c].items():
                            torch.testing.assert_close(dict(method.model.named_parameters())[n], value, rtol=0, atol=0)
                    global_state = {n: sum(method.client_weights[c]*updates[c][n] for c in updates)
                                    for n in global_state}
                    method.server_aggre()
                    for n, value in global_state.items():
                        # In-place add(alpha=weight) can fuse multiply/add;
                        # the independently summed mean may differ by one ULP.
                        torch.testing.assert_close(value, method.global_state[n], rtol=1e-6, atol=1e-8)
                    # Both independent optimizers receive the exact same server
                    # broadcast; their local Adam states/updates must match bitwise.
                    global_state = copy.deepcopy(method.global_state)
                self.assertEqual({int(v['step']) for v in method.optimizer_states[0]['state'].values()}, {3})
                self.assertEqual({int(v['step']) for v in method.optimizer_states[1]['state'].values()}, {6})
                restored = make_toy_method(algorithm)
                restored.load_state_dict(copy.deepcopy(method.state_dict()))
                assert_nested(self, method.state_dict(), restored.state_dict())
                self.assertTrue(all('.lora_' in n or n.startswith('head.') for n in method.global_state))

    def test_fedsa_averages_only_B_selects_one_head_and_preserves_clients(self):
        method = make_toy_method('fedsalora_sam')
        for c, state in method.private_states.items():
            for name, value in state.items():
                value.fill_((1 if c == 0 else 5) if '.lora_B' in name else (3 if c == 0 else 9))
        original = copy.deepcopy(method.state_dict())

        def validation(model, loader, device, classes):
            return {'dice': .9 if float(model.head.bias[0].detach()) == 9 else .2}

        with patch('alg.SAM.fedsalora_sam.evaluate', validation):
            result = method.prepare_evaluation({0: object(), 1: object()}, 'cpu', ['OD', 'OC'])
        self.assertEqual(result['selected_head_client'], 1)
        global_model = method.global_model()
        torch.testing.assert_close(global_model.adapter.lora_B, torch.full_like(global_model.adapter.lora_B, 3))
        torch.testing.assert_close(global_model.head.bias, torch.full_like(global_model.head.bias, 9))
        assert_nested(self, original['private_states'], method.private_states)
        assert_nested(self, original['global_state'], method.global_state)
        assert_nested(self, original['optimizer_states'], method.optimizer_states)
        private_model = method.personal_model(0)
        torch.testing.assert_close(private_model.adapter.lora_B, torch.ones_like(private_model.adapter.lora_B))
        torch.testing.assert_close(private_model.head.bias, torch.full_like(private_model.head.bias, 3))
        self.assertTrue(all(not is_private(n) for n in method.global_state))
        restored = make_toy_method('fedsalora_sam')
        restored.load_state_dict(copy.deepcopy(method.state_dict()))
        self.assertEqual(restored.selected_global_head, 1)
        torch.testing.assert_close(restored.global_model().head.bias, torch.full_like(private_model.head.bias, 9))
        with patch('alg.SAM.fedsalora_sam.evaluate', return_value={'dice': .5}):
            self.assertEqual(method.prepare_evaluation({0: None, 1: None}, 'cpu', ['OD', 'OC'])['selected_head_client'], 0)


class ObjectiveLoopTests(unittest.TestCase):
    def run_toy(self, directory, *extra):
        args = args_for('fedsalora_sam', '--save_path', directory, '--checkpoint_every', '10', *extra)
        with patch.object(FedSALoRASAM, 'build_model', lambda self, args: TinyLoRASegmenter()), \
             patch('main_sam.get_nuclei_loaders', fake_loaders), contextlib.redirect_stdout(io.StringIO()):
            main_sam.run_single_experiment(args, 3)
        prefix = Path(directory)/'fedsalora_sam_unseen3_seed0'
        return prefix, json.loads(Path(str(prefix)+'_result.json').read_text())

    def test_P_selects_strict_small_improvements_and_stops_after_minimum_50(self):
        calls = []
        def scripted(method, val, test, unseen, device):
            r = len(calls)+1
            calls.append(r)
            p = .5 if r < 10 else .5005 if r < 20 else .5008
            method.selected_global_head = 0
            return dict(G_val=.6+r/1000, P_val=p, X_val=999,
                        A_G=r/100, A_P=r/200, A_U=1-r/100, O_bar=(r/100+r/200+1-r/100)/3,
                        details={k:{} for k in ['G_val','P_val','G_test','P_test','U']})
        with tempfile.TemporaryDirectory() as directory, patch('main_sam.evaluate_round', scripted):
            prefix, result = self.run_toy(directory, '--iters', '200')
            self.assertEqual((result['selection_metric'], result['best_round'], result['stopped_round']),
                             ('P_val',20,50))
            self.assertEqual(result['X_val'], .5008)
            self.assertEqual(result['A_G'], .2)
            self.assertEqual(result['A_P'], .1)
            last = torch.load(str(prefix)+'_last.pth', weights_only=False)
            best = torch.load(str(prefix)+'.pth', weights_only=False)
            self.assertEqual(last['selection']['early_stop_ref'], .5)
            self.assertEqual(last['selection']['bad_evaluations'], 49)
            self.assertEqual(best['round'], 20)
            self.assertEqual(best['method']['selected_global_head'], 0)
            self.assertTrue(best['method']['optimizer_states'])

    def test_resume_restores_adam_and_personal_states_exactly(self):
        options = ['--iters','5','--checkpoint_every','2','--patience','0']
        with tempfile.TemporaryDirectory() as directory:
            full_prefix, full = self.run_toy(str(Path(directory)/'full'), *options)
            original = FedAvgSAM.client_train
            def interrupt(self, client, loader, round_idx):
                if round_idx == 3:
                    raise RuntimeError('interrupted after saved rounds')
                return original(self, client, loader, round_idx)
            with patch.object(FedAvgSAM, 'client_train', interrupt), self.assertRaises(RuntimeError):
                self.run_toy(str(Path(directory)/'resume'), *options)
            resumed_prefix, resumed = self.run_toy(str(Path(directory)/'resume'), *options, '--resume')
            self.assertEqual(full, resumed)
            for suffix in ('.pth','_last.pth'):
                a=torch.load(str(full_prefix)+suffix,weights_only=False)
                b=torch.load(str(resumed_prefix)+suffix,weights_only=False)
                assert_nested(self,a['method'],b['method'])
            self.assertEqual(read_jsonl(str(full_prefix)+'_evals.jsonl'),read_jsonl(str(resumed_prefix)+'_evals.jsonl'))

    def test_launcher_builds_56_consistent_runs_and_summary_rejects_mixed_policy(self):
        env=dict(os.environ,SAM_PLAN_ONLY='1',SAM_PYTHON=sys.executable)
        for key in ('SAM_SAVE_DIR','SAM_SELECTION_POLICY','SAM_INPUT_NORMALIZATION','SAM_RECIPE'):
            env.pop(key,None)
        plans=[]
        for script in ('run_sam_benchmark.sh','run_medsam_benchmark.sh'):
            proc=subprocess.run(['bash',script,'1,3','full_lora','all'],cwd=ROOT,env=env,
                                capture_output=True,text=True,check=True)
            plans.extend(json.loads(line) for line in proc.stdout.splitlines())
        self.assertEqual(len(plans),56)
        self.assertEqual(len({p['log'] for p in plans}),56)
        for p in plans:
            args=main_sam.parse_args(p['command'][3:])
            self.assertEqual(args.recipe,'unified')
            self.assertEqual(selection_metric(args),'P_val' if args.alg=='fedsalora_sam' else 'G_val')
            self.assertIn('sam_unified_v1',args.save_path)
        with self.assertRaisesRegex(ValueError,'selection policies'):
            summarize_sam._check_training_protocols([
                {'training_protocol':{'recipe':'sam_unified_v1','selection_policy':'objective'}},
                {'training_protocol':{'recipe':'sam_unified_v1','selection_policy':'balanced'}}])


if __name__ == '__main__':
    unittest.main()
