"""AST source parity, dual-tower selection, FL isolation, costs and resume."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from timm.models.vision_transformer import Block
from transformers import BertConfig, BertModel

from alg.CLIP.clipast import clipast
from main_leave_one_out import parse_args, run_single_experiment
from network.CLIP.clip_ast import (BiomedCLIPASTClassifier, SeparateQKV, adaptive_scores,
                              ast_objective, select_top_parameters)
from util.clip.efficiency import CLIPEfficiencyTracker
from util.clip.evaluation import load_resume, save_last_checkpoint, _experiment_fingerprint, _server_eval_for_client


def tokenize(labels):
    return torch.tensor([[1, 2 + sum(map(ord, label)) % 24, 2, 0] for label in labels])


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Module()
        self.trunk.patch_embed = nn.Linear(4, 8)
        self.trunk.blocks = nn.ModuleList([Block(8, 2, mlp_ratio=2, qkv_bias=True) for _ in range(2)])
        self.trunk.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 6)

    def forward(self, x):
        x = self.trunk.patch_embed(x)
        for block in self.trunk.blocks:
            x = block(x)
        return self.head(self.trunk.norm(x).mean(1))


class Pool(nn.Module):
    def forward(self, out, mask):
        return (out.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = Visual()
        self.text = nn.Module()
        config = BertConfig(vocab_size=32, hidden_size=8, num_hidden_layers=2,
                            num_attention_heads=2, intermediate_size=16,
                            hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
        self.text.config = config
        self.text.transformer = BertModel(config, add_pooling_layer=False)
        self.text.pooler = Pool()
        self.text.proj = nn.Linear(8, 6)
        self.logit_scale = nn.Parameter(torch.tensor(2.))


def make_model():
    torch.manual_seed(18)
    backbone = Backbone()
    with patch('network.CLIP.clip_ast.open_clip.create_model_and_transforms', return_value=(backbone, None, None)), \
            patch('network.CLIP.clip_ast.open_clip.get_tokenizer', return_value=tokenize):
        return BiomedCLIPASTClassifier(3, ['alpha', 'beta', 'gamma'])


def official_functions(*names):
    path = Path('/data/zlh/code/CLIP/CLIP-AST/main.py')
    if not path.exists():
        raise unittest.SkipTest('optional official CLIP-AST repository is not installed')
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {'torch': torch, 'F': F, 'np': np, 'tqdm': lambda x: x,
                 'test': lambda *a: 0., 'cls_acc': lambda logits, y: 0.,
                 'clip_classifier': lambda names, template, model, **kw:
                     F.normalize(model._encode_class_text(), dim=-1).t()}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class CLIPASTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def algorithm(self, **kwargs):
        args = parse_args(['--alg', 'clipast', '--device', 'cpu', '--iters', '3'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 3, 2
        args.label_names = ['alpha', 'beta', 'gamma']
        for key, value in kwargs.items():
            setattr(args, key, value)
        server = make_model()
        with patch('alg.CLIP.clipast.modelsel', return_value=(
                server, [copy.deepcopy(server) for _ in range(3)], [.5, .5, 0.])):
            algorithm = clipast(args)
        generator = torch.Generator().manual_seed(41)
        loaders = [DataLoader(TensorDataset(torch.randn(n, 3, 4, generator=generator), torch.arange(n) % 3), batch_size=2)
                   for n in (2, 6)] + [None]
        algorithm.attach_train_loaders(loaders)
        return algorithm, loaders

    def run_round(self, algorithm, loaders, tracker, idx):
        algorithm.prepare_round(idx, loaders, tracker)
        for cid in algorithm.visible:
            for _ in range(algorithm.args.wk_iters):
                algorithm.client_train(cid, loaders[cid], idx)
        algorithm.server_aggre()
        tracker.complete_round()

    def test_defaults_and_fingerprint(self):
        args = parse_args(['--alg', 'clipast'])
        self.assertEqual((args.model, args.lr, args.weight_decay), ('biomedclip_ast', 2e-5, .01))
        self.assertEqual((args.ast_top_k, args.ast_search_epochs), (6, 1))
        self.assertEqual((args.ast_image_weight, args.ast_text_weight, args.ast_logit_weight), (1., 1., 1.))
        original = _experiment_fingerprint(args)
        args.ast_top_k = 5
        self.assertNotEqual(original, _experiment_fingerprint(args))
        for flags in (['--model', 'biomedclip_lora'], ['--ast_top_k', '17'], ['--ast_search_epochs', '0'],
                      ['--ast_text_weight', 'nan'], ['--lr', '0'], ['--weight_decay', '-1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['--alg', 'clipast', *flags])

    def test_qkv_split_preserves_values_gradients_and_parameter_count(self):
        layer = nn.Linear(8, 24)
        separate = SeparateQKV(layer)
        x = torch.randn(3, 5, 8)
        torch.testing.assert_close(layer(x), separate(x), rtol=0, atol=0)
        separate(x).square().sum().backward()
        layer(x).square().sum().backward()
        torch.testing.assert_close(torch.cat([getattr(separate, s + '_proj_weight').grad for s in ('q', 'k', 'v')]), layer.weight.grad)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), sum(p.numel() for p in separate.parameters()))

    def test_dual_tower_scope_and_nonselected_original_parameters_stay_frozen(self):
        model = make_model()
        self.assertEqual(len(model.ast_blocks), 4)
        self.assertTrue(all(len(names) == 16 for names in model.ast_blocks.values()))
        chosen = [names[0] for names in model.ast_blocks.values()]
        model.select_parameters(chosen)
        self.assertEqual({n for n, p in model.named_parameters() if p.requires_grad}, set(chosen))
        image, text = model.normalized_features(torch.randn(3, 3, 4))
        F.cross_entropy(100 * image @ text.t(), torch.arange(3)).backward()
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for n, p in model.named_parameters() if n.startswith('text_transformer')))
        with self.assertRaises(ValueError):
            model.select_parameters(['text_proj.weight'])

    def test_selection_scores_match_official_function_including_ties(self):
        algorithm, _ = self.algorithm()
        model = algorithm.server_model
        optimizer = algorithm._optimizer(model)
        reference = nn.Module()
        reference.resblocks = nn.ModuleList()
        mapping = {}
        for names in model.ast_blocks.values():
            block = nn.Module()
            for index, name in enumerate(names):
                alias = f'candidate_{index}'
                p = dict(model.named_parameters())[name]
                block.register_parameter(alias, p)
                mapping[f'resblocks.{len(reference.resblocks)}.{alias}'] = name
                # Repeated moments exercise official stable sort tie-breaking.
                optimizer.state[p]['exp_avg_sq'] = torch.full_like(p, .1 * (index % 8))
            reference.resblocks.append(block)
        scores = adaptive_scores(model, optimizer)
        expected = official_functions('compute_adaptive_lrs')['compute_adaptive_lrs'](
            reference, optimizer, ['candidate_'], train_num=6, layer_num=4)
        actual = select_top_parameters(model.ast_blocks, scores, 6)
        self.assertEqual(set(actual), {mapping[name] for name in expected})
        first = model.candidate_names[0]
        self.assertAlmostEqual(scores[first], 1 / 1e-4, places=3)

    def test_training_updates_match_released_stage2_code(self):
        algorithm, loaders = self.algorithm(iters=1)
        model = algorithm.client_model[1]
        model.select_parameters(model.candidate_names)
        reference = copy.deepcopy(model).eval()
        # Official train() only needs encode_image and the classifier function.
        reference.encode_image = reference._image_features
        teacher = copy.deepcopy(algorithm.teacher).eval()
        teacher.encode_image = teacher._image_features
        # Make all SCL terms nonzero, while keeping the official initial text
        # target equal to the pretrained reference (perturb visual side only).
        with torch.no_grad():
            next(model.visual.trunk.blocks.parameters()).add_(.05)
            next(reference.visual.trunk.blocks.parameters()).add_(.05)
        cfg = dict(lr=2e-5, train_epoch=1, kd_img_loss=1., kd_txt_loss=1., kd_logit_loss=1.)
        dataset = SimpleNamespace(classnames=['alpha', 'beta', 'gamma'],
                                  template=['This is a dermoscopic image of {}.'])
        with patch.object(torch.Tensor, 'cuda', lambda tensor, *a, **k: tensor), contextlib.redirect_stdout(io.StringIO()):
            official_functions('train')['train'](cfg, None, dataset, reference, teacher, loaders[1], None)
        algorithm._train_epoch(1, loaders[1], algorithm.optimizers[1], algorithm.schedulers[1])
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)

    def test_objective_gradient_and_kl_denominator(self):
        # Text and logit consistency gradients must survive double-tower tuning.
        image, text = torch.randn(2, 4, requires_grad=True), torch.randn(3, 4, requires_grad=True)
        ri, rt = torch.randn(2, 4), torch.randn(3, 4)
        loss, logits, terms = ast_objective(image, text, ri, rt, torch.tensor([0, 1]))
        expected_kl = F.kl_div(F.log_softmax(logits, 1), F.softmax(100 * ri @ rt.t(), 1), reduction='batchmean') / 3
        torch.testing.assert_close(terms['logit_consistency_loss'], expected_kl)
        loss.backward()
        self.assertGreater(image.grad.abs().sum().item(), 0)
        self.assertGreater(text.grad.abs().sum().item(), 0)

    def test_selection_reset_weighted_fedavg_cost_and_heldout_isolation(self):
        algorithm, loaders = self.algorithm()
        tracker = CLIPEfficiencyTracker(algorithm)
        initial = copy.deepcopy(algorithm.server_model.state_dict())
        with torch.no_grad():
            for p in algorithm.client_model[2].parameters():
                p.fill_(float('nan'))
        algorithm.prepare_round(0, loaders, tracker)
        self.assertEqual(algorithm.client_weight, [.25, .75, 0.])
        self.assertEqual(set(algorithm.selection_scores), {0, 1})
        for cid in algorithm.visible:
            for name, value in algorithm.client_model[cid].state_dict().items():
                torch.testing.assert_close(value, initial[name], rtol=0, atol=0)
            self.assertEqual(len(algorithm.optimizers[cid].state), 0)
        self.assertEqual(len(algorithm.selection_records), 2)
        selected = set(algorithm.selected_names)
        for cid in algorithm.visible:
            algorithm.client_train(cid, loaders[cid], 0)
            for name, p in algorithm.client_model[cid].named_parameters():
                if name not in selected:
                    torch.testing.assert_close(p, initial[name], rtol=0, atol=0)
        before = {cid: copy.deepcopy(algorithm.client_model[cid].state_dict()) for cid in algorithm.visible}
        algorithm.server_aggre()
        tracker.complete_round()
        for name in selected:
            expected = .25 * before[0][name] + .75 * before[1][name]
            torch.testing.assert_close(algorithm.server_model.state_dict()[name], expected)
        for p in algorithm.client_model[2].parameters():
            self.assertTrue(torch.isnan(p).all())
        for cid in algorithm.visible:
            self.assertEqual(algorithm.client_eval(cid, loaders[cid]), algorithm.server_eval(loaders[cid]))
        values = sum(dict(algorithm.server_model.named_parameters())[n].numel() * 4 for n in selected)
        stats = tracker.snapshot()['overall']
        self.assertEqual(stats['cumulative_upload_bytes'], 2 * (values + 4 * 64))
        self.assertEqual(stats['cumulative_download_bytes'], 2 * (values + 8 * 24))
        self.run_round(algorithm, loaders, tracker, 1)
        stats = tracker.snapshot()['overall']
        self.assertEqual(stats['cumulative_upload_bytes'], 4 * values + 2 * 4 * 64)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in algorithm.teacher.parameters()))

    def test_resume_reuses_selection_and_optimizer_schedule(self):
        algorithm, loaders = self.algorithm()
        tracker = CLIPEfficiencyTracker(algorithm)
        self.run_round(algorithm, loaders, tracker, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'model.pth')
            save_last_checkpoint(algorithm, path, 1, [0.] * 3, [0.] * 3, 0, None, tracker=tracker)
            restored, new_loaders = self.algorithm()
            new_tracker = CLIPEfficiencyTracker(restored)
            status = load_resume(restored, path, tracker=new_tracker)
            self.assertEqual(status['start_iter'], 1)
            self.assertEqual(restored.selected_names, algorithm.selected_names)
            with patch.object(restored, '_select', side_effect=AssertionError('must not reselect')):
                self.run_round(restored, new_loaders, new_tracker, 1)
            self.run_round(algorithm, loaders, tracker, 1)
            for a, b in zip(algorithm.server_model.parameters(), restored.server_model.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual(new_tracker.snapshot(), tracker.snapshot())
        bad = copy.deepcopy(algorithm.clip_checkpoint_state_dict())
        bad['selected_names'] = []
        with self.assertRaises(ValueError):
            algorithm.validate_clip_checkpoint_state_dict(bad)

    def test_heterogeneous_classes_and_bacc(self):
        algorithm, loaders = self.algorithm()
        algorithm.client_model[1].set_class_tokens(tokenize(
            ['This is a dermoscopic image of red.', 'This is a dermoscopic image of blue.']))
        x = torch.randn(4, 3, 4)
        loaders[1] = DataLoader(TensorDataset(x, torch.tensor([0, 1, 0, 1])), batch_size=2)
        # Use one epoch directly to isolate label-space correctness.
        algorithm.client_model[1].select_parameters(algorithm.client_model[1].candidate_names)
        algorithm._train_epoch(1, loaders[1], algorithm.optimizers[1], algorithm.schedulers[1])
        self.assertEqual(algorithm.client_model[1](x).shape, (4, 2))
        tokens = algorithm.server_model.class_tokens.clone()
        algorithm.args.client_label_names = [['alpha', 'beta', 'gamma'], ['red', 'blue'], ['unknown']]
        with patch('util.clip.model_selection._build_class_tokens', side_effect=lambda labels, device: tokenize(
                [f'This is a dermoscopic image of {x}.' for x in labels])):
            _server_eval_for_client(algorithm.args, algorithm, loaders[1], 1)
        torch.testing.assert_close(algorithm.server_model.class_tokens, tokens)
        labels = torch.tensor([0] * 9 + [1])
        evaluation = DataLoader(TensorDataset(torch.randn(10, 3, 4), labels), batch_size=10)
        with patch.object(algorithm.server_model, 'forward', return_value=torch.tensor([[2., 0., 0.]] * 10)):
            self.assertEqual(algorithm.server_eval(evaluation)[1], .5)

    def test_entrypoint_records_selection_losses_and_final_metrics(self):
        algorithm, loaders = self.algorithm(iters=2, eval_every=1, patience=0, min_train_rounds=0,
                                             checkpoint_every=2, record_details=True)
        args = algorithm.args
        args.unseen_data = loaders[0]
        with tempfile.TemporaryDirectory() as folder:
            args.save_path, args.root_dir = folder, folder
            with patch('main_leave_one_out.get_data', return_value=lambda a: (loaders, loaders, loaders)), \
                    patch('main_leave_one_out.algs.get_algorithm_class', return_value=lambda a: algorithm), \
                    patch.object(algorithm, 'attach_train_loaders'), contextlib.redirect_stdout(io.StringIO()):
                result = run_single_experiment(args, 2)
            self.assertEqual(result['stopped_round'], 2)
            self.assertEqual(result['selection_phase']['total_search_optimizer_steps'], 4)
            base = Path(folder) / 'clipast_biomedclip_ast_unseen2_seed0'
            config = json.loads(Path(str(base) + '_config.json').read_text())
            self.assertIn('image_L1', config['objective'])
            self.assertEqual(config['selection_stage']['extra_epochs_per_visible_client'], 1)
            records = [json.loads(line) for line in Path(str(base) + '_algorithm_rounds.jsonl').read_text().splitlines()]
            self.assertEqual(len(records[0]['selection']['client_training']), 2)
            self.assertIsNone(records[1]['selection'])
            self.assertTrue(Path(str(base) + '_last.pth').exists())
            self.assertTrue(Path(str(base) + '_training_loss.png').exists())


@unittest.skipUnless(os.environ.get('CLIP_AST_REAL_SMOKE') == '1', 'opt-in cached BiomedCLIP CUDA smoke')
class CLIPASTRealModelTests(unittest.TestCase):
    def test_cached_biomedclip_bf16_two_rounds(self):
        self.assertTrue(torch.cuda.is_available())
        args = parse_args(['--alg', 'clipast', '--iters', '2', '--batch', '2'])
        args.n_clients, args.num_classes, args.unseen_client = 3, 2, 2
        args.label_names = ['Melanoma', 'Melanocytic nevi']
        torch.manual_seed(0)
        algorithm = clipast(args)
        self.assertEqual(len(algorithm.server_model.ast_blocks), 24)
        self.assertEqual(len(algorithm.server_model.candidate_names), 384)
        loaders = [DataLoader(TensorDataset(torch.randn(2, 3, 224, 224), torch.tensor([0, 1])), batch_size=2)
                   for _ in range(2)] + [None]
        algorithm.attach_train_loaders(loaders)
        tracker = CLIPEfficiencyTracker(algorithm)
        for idx in range(2):
            algorithm.prepare_round(idx, loaders, tracker)
            for cid in algorithm.visible:
                with tracker.track_client_cuda(cid, args.device):
                    result = algorithm.client_train(cid, loaders[cid], idx)
                self.assertTrue(np.isfinite(result[0]))
            algorithm.server_aggre()
            tracker.complete_round()
        self.assertEqual(len(algorithm.selected_names), 144)
        self.assertEqual(sum(n.startswith('text_transformer.') for n in algorithm.selected_names), 72)
        state = algorithm.optimizers[0].state
        for root in ('visual.', 'text_transformer.'):
            self.assertTrue(any(p in state for n, p in algorithm.client_model[0].named_parameters() if n.startswith(root)))
        self.assertEqual(algorithm.server_eval(loaders[0]), algorithm.client_eval(0, loaders[0]))
        self.assertGreater(tracker.snapshot()['overall']['peak_cuda_bytes'], 0)
        print(json.dumps({'smoke': 'BiomedCLIP BF16, synthetic batches, 2 visible + 1 held-out',
                          'selection': algorithm.clip_selection_summary(),
                          'efficiency': tracker.snapshot()['overall']}, indent=2))


if __name__ == '__main__':
    unittest.main()
