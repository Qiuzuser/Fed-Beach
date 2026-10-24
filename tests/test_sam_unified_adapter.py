"""Unified Adapter contracts: two branches, state continuity and both backbones."""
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
from torch.utils.data import DataLoader, TensorDataset

import main_sam
from alg.SAM.algs_sam import get_algorithm_class
from network.SAM import sam_seg
from network.SAM.sam_adapter import BottleneckAdapter, inject_sam_adapter
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tests.test_sam_feddgga import assert_nested
from tests.test_sam_main import read_jsonl
from tools.sam.summarize_sam import _check_training_protocols
from util.sam.protocol import ADAPTER_METHODS, ADAPTER_VERSION, training_metadata, selection_metric

ROOT = Path(__file__).resolve().parents[1]


def without_timing(value):
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items() if 'seconds' not in str(k)}
    if isinstance(value, list): return [without_timing(v) for v in value]
    if isinstance(value, tuple): return tuple(without_timing(v) for v in value)
    return value


def arguments(algorithm, backbone='sam', *extra):
    return main_sam.parse_args(['--dataset', 'nuclei', '--backbone', backbone, '--alg', algorithm,
                               '--device', 'cpu', '--num_workers', '0', *extra])


def tiny_model(args):
    model = TinySegmenter()
    model.head = torch.nn.Conv2d(4, 1, 1)
    return model


def dataset(n, seed):
    x, y = tiny_dataset(n, seed).tensors
    return TensorDataset(x, y[:, :1])


def make_method(algorithm, sizes=None, **overrides):
    args = arguments(algorithm)
    for k, v in overrides.items():
        setattr(args, k, v)
    cls = get_algorithm_class(algorithm)
    with patch.object(cls, 'build_model', lambda self, a: tiny_model(a)):
        return cls(args, sizes or {0: 4, 1: 2})


def fake_loaders(args, unseen):
    visible = [c for c in range(7) if c != unseen]
    def loader(c, split):
        return DataLoader(dataset(2, c + 10*split), batch_size=args.batch,
                          shuffle=split == 0, generator=torch.Generator() if split == 0 else None)
    return ({c:loader(c, 0) for c in visible}, {c:loader(c, 1) for c in visible},
            {c:loader(c, 2) for c in visible}, loader(unseen, 3))


def run(algorithm, backbone, path, resume=False):
    args = arguments(algorithm, backbone, '--save_path', str(path), '--iters', '4',
                     '--batch', '2', '--eval_batch', '2', '--eval_every', '1',
                     '--checkpoint_every', '1', '--patience', '0')
    args.resume = resume
    cls = get_algorithm_class(algorithm)
    def identify(a):
        a.checkpoint_sha256 = 'test-'+backbone
    with patch.object(cls, 'build_model', lambda self, a: tiny_model(a)), \
            patch('main_sam.get_nuclei_loaders', fake_loaders), \
            patch('main_sam.identify_checkpoint', identify), \
            contextlib.redirect_stdout(io.StringIO()):
        main_sam.run_single_experiment(args, 6)
    prefix = path/f'{algorithm}_unseen6_seed0'
    return prefix, json.loads(Path(str(prefix)+'_result.json').read_text())


class UnifiedAdapterTests(unittest.TestCase):
    def test_defaults_criteria_and_old_recipe_separation(self):
        for backbone in ('sam', 'medsam'):
            for alg in ADAPTER_METHODS:
                args = arguments(alg, backbone)
                info = training_metadata(args)
                self.assertEqual((args.lr, args.weight_decay, args.adapter_mlp_ratio, args.adapter_scale),
                                 (1e-4, 0, .25, .5))
                self.assertEqual(args.input_normalization, backbone)
                self.assertEqual((info['optimizer']['name'], info['optimizer']['schedule']), ('Adam', 'none'))
                self.assertEqual(info['adapter']['version'], ADAPTER_VERSION)
                self.assertEqual(info['adapter']['trainable_per_model'], 7_299_461)
                self.assertEqual(selection_metric(args), 'P_val' if alg == 'ditto_sam' else 'G_val')
                if alg == 'ditto_sam':
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main_sam.parse_args(['--alg', alg, '--recipe', 'legacy'])
                else:
                    legacy = main_sam.parse_args(['--alg', alg, '--dataset', 'nuclei', '--recipe', 'legacy'])
                    self.assertNotEqual(main_sam.experiment_fingerprint(args, 6),
                                        main_sam.experiment_fingerprint(legacy, 6))
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    arguments(alg, backbone, '--lr', '.01')
        self.assertEqual(main_sam.parse_args(['--recipe', 'legacy', '--alg', 'feddgga_sam']).ga_momentum, .9)

    def test_real_vit_b_nuclei_scope_and_budget(self):
        with torch.device('meta'):
            model = inject_sam_adapter(sam_seg.SAMSegmenter(None, num_classes=1))
        trained = {n:p for n,p in model.named_parameters() if p.requires_grad}
        self.assertEqual(sum(isinstance(m, BottleneckAdapter) for m in model.modules()), 30)
        self.assertEqual(sum(p.numel() for n,p in trained.items() if n.startswith('image_encoder.')), 7_100_928)
        self.assertEqual(sum(p.numel() for n,p in trained.items() if n.startswith('mask_decoder.')), 198_528)
        self.assertEqual(sum(p.numel() for p in trained.values()), 7_299_461)
        self.assertTrue(all('adapter.' in n or n.startswith('head.') for n in trained))
        self.assertEqual(model.head.weight.shape, (1,4,1,1))
        self.assertFalse(any(p.requires_grad for p in model.prompt_encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.mask_decoder.iou_prediction_head.parameters()))

    def test_methods_and_backbones_pair_adapter_and_head_initialization(self):
        from tests.test_sam_adapter import small_segmenter
        reference = None
        for backbone in ('sam', 'medsam'):
            for alg in ADAPTER_METHODS:
                args = arguments(alg, backbone)
                cls = get_algorithm_class(alg)
                def segmenter(a):
                    model = small_segmenter()
                    model.head = torch.nn.Conv2d(4, 1, 1)
                    return model
                torch.manual_seed(17)
                with patch('alg.SAM.fedavg_sam.sam_seg.build_sam_segmenter', segmenter):
                    method = cls(args, {0:1,1:3})
                if reference is None:
                    reference = copy.deepcopy(method.global_state)
                assert_nested(self, method.global_state, reference)
                if alg == 'ditto_sam':
                    for c in method.personal_states:
                        assert_nested(self, method.personal_states[c], reference)
                        for n, p in method.personal_states[c].items():
                            self.assertNotEqual(p.data_ptr(), method.global_state[n].data_ptr())
                del method
                gc.collect()

    def test_adam_numerical_reference_broadcast_and_branch_independence(self):
        for alg in ADAPTER_METHODS:
            torch.manual_seed(23)
            method = make_method(alg)
            local = {c:copy.deepcopy(method.model) for c in (0,1)}
            opts = {c:torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-4)
                    for c,m in local.items()}
            personal = {c:copy.deepcopy(m) for c,m in local.items()} if alg == 'ditto_sam' else {}
            private_opts = {c:torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=1e-4)
                            for c,m in personal.items()}
            for r in range(3):
                for c in (0,1):
                    with torch.no_grad():
                        for n,p in local[c].named_parameters():
                            if p.requires_grad: p.copy_(method.global_state[n])
                    loader = DataLoader(dataset(4 if c==0 else 2, 7+c),batch_size=2)
                    branches = [(personal[c],private_opts[c],True)] if personal else []
                    branches.append((local[c],opts[c],False))
                    for model,opt,is_private in branches:
                        for x,y in loader:
                            loss=F.binary_cross_entropy_with_logits(model(x), y, pos_weight=torch.tensor(2.))
                            if is_private:
                                loss=loss+.5*method.args.ditto_lambda*sum((p-method.global_state[n]).square().sum()
                                              for n,p in model.named_parameters() if p.requires_grad)
                            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    method.client_train(c,loader,r)
                    assert_nested(self,method.optimizer_states[c],opts[c].state_dict())
                    assert_nested(self,method._trainable_state(),
                                  {n:p.detach() for n,p in local[c].named_parameters() if p.requires_grad})
                    if personal:
                        assert_nested(self,method.personal_optimizer_states[c],private_opts[c].state_dict())
                        assert_nested(self,method.personal_states[c],
                                      {n:p.detach() for n,p in personal[c].named_parameters() if p.requires_grad})
                        a=next(iter(method.optimizer_states[c]['state'].values()))['exp_avg']
                        b=next(iter(method.personal_optimizer_states[c]['state'].values()))['exp_avg']
                        self.assertNotEqual(a.data_ptr(),b.data_ptr())
                    if alg=='feddgga_sam': method.observe_client_validation(c,.6+.1*c)
                method.server_aggre()
                if alg=='feddgga_sam':
                    method.adjust_aggregation_weights(r,{0:.55,1:.75})
                    self.assertFalse(method.scheduler_states)
                self.assertEqual(method.make_optimizer().param_groups[0]['lr'],1e-4)
            self.assertEqual(float(next(iter(method.optimizer_states[0]['state'].values()))['step']),6.)
            self.assertEqual(float(next(iter(method.optimizer_states[1]['state'].values()))['step']),3.)
            restored=make_method(alg)
            restored.load_state_dict(copy.deepcopy(method.state_dict()))
            assert_nested(self,restored.state_dict(),method.state_dict())

    def test_complete_round_resume_on_both_backbones_including_private_and_ga(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in ('sam','medsam'):
                for alg in ADAPTER_METHODS:
                    with self.subTest(backbone=backbone,method=alg):
                        base=Path(tmp)/backbone/alg
                        a, full=run(alg,backbone,base/'full')
                        cls=get_algorithm_class(alg);original=cls.client_train
                        def crash(self,c,loader,r):
                            if r==2: raise RuntimeError('planned interruption')
                            return original(self,c,loader,r)
                        with patch.object(cls,'client_train',crash), self.assertRaisesRegex(RuntimeError,'planned'):
                            run(alg,backbone,base/'interrupted')
                        b, resumed=run(alg,backbone,base/'interrupted',resume=True)
                        for key in ('A_G','A_P','A_U','O_bar','G_val','P_val','X_val','best_round'):
                            self.assertEqual(full[key],resumed[key])
                        for suffix in ('.pth','_last.pth'):
                            ca=torch.load(str(a)+suffix,weights_only=False)
                            cb=torch.load(str(b)+suffix,weights_only=False)
                            assert_nested(self,without_timing(ca['method']),without_timing(cb['method']))
                        evals=read_jsonl(str(b)+'_evals.jsonl')
                        metric='P_val' if alg=='ditto_sam' else 'G_val'
                        self.assertEqual(resumed['best_round'],max(evals,key=lambda e:e[metric])['round'])
                        if alg=='ditto_sam':
                            state=torch.load(str(b)+'_last.pth',weights_only=False)['method']
                            self.assertEqual(len(state['personal_optimizer_states']),6)
                            self.assertEqual(state['completed_rounds'],4)
                            self.assertNotIn('teacher_states',state)
                        else: self.assertEqual(full['A_G'],full['A_P'])

    def test_version_guard_does_not_mix_old_unified_adapter_runs(self):
        record={'alg':'ditto_sam','training_protocol':training_metadata(arguments('ditto_sam'))}
        old=copy.deepcopy(record);del old['training_protocol']['adapter']
        with self.assertRaisesRegex(ValueError,'Adapter recipe'):
            _check_training_protocols([record,old])
        _check_training_protocols([record])

    def test_adapter_launcher_includes_ditto_without_public_data(self):
        env={**os.environ,'SAM_PLAN_ONLY':'1','SAM_PYTHON':sys.executable}
        for key in ('SAM_FLAT_OUTPUT','SAM_INPUT_NORMALIZATION','SAM_SAVE_DIR','SAM_RECIPE'):
            env.pop(key,None)
        tasks=[]
        for script in ('run_sam_benchmark.sh','run_medsam_benchmark.sh'):
            output=subprocess.check_output(['bash',script,'0,1','adapter','all'],cwd=ROOT,env=env,text=True)
            tasks.extend(json.loads(line) for line in output.splitlines())
        self.assertEqual(len(tasks),42)
        self.assertEqual(len({(t['method'],t['backbone'],t['fold']) for t in tasks}),42)
        self.assertEqual({t['method'] for t in tasks}, set(ADAPTER_METHODS))
        for t in tasks:
            args=main_sam.parse_args(t['command'][3:])
            self.assertEqual((args.lr,args.weight_decay,args.batch,args.iters),(1e-4,0,4,200))
            self.assertIn(t['method'],ADAPTER_METHODS)
            self.assertEqual(args.input_normalization,t['backbone'])


if __name__=='__main__':
    unittest.main()
