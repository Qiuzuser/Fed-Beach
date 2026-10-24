"""Common Selective scope/recipe and current three-method roster."""
import contextlib
import copy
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

import main_sam
from alg.SAM.algs_sam import ALGORITHMS, LEGACY_ALGORITHMS, get_algorithm_class
from network.SAM.sam_seg import SAMSegmenter
from network.SAM.sam_selective import configure_late_ft
from network.SAM.sam_fedspu import configure_fedspu, SAMNeuronSelector
from network.SAM.sam_gps import configure_gps, SAMGPSSelector
from tests.test_sam_fedspu import small_model, fake_nuclei_loaders
from tests.test_sam_fedsav2 import assert_nested
from tests.test_sam_main import read_jsonl
from tools.sam.summarize_sam import (METHOD_ORDER, build_markdown, collect, collect_progress,
                                  _check_training_protocols)
from util.sam.protocol import SELECTIVE_METHODS, SELECTIVE_VERSION, training_metadata

ROOT=Path(__file__).resolve().parents[1]


def args_for(algorithm, backbone='sam', *extra):
    return main_sam.parse_args(['--dataset','nuclei','--backbone',backbone,'--alg',algorithm,
                                '--device','cpu','--num_workers','0',*extra])


def run(algorithm, backbone, path, resume=False):
    args=args_for(algorithm,backbone,'--save_path',str(path),'--iters','3','--batch','2',
                  '--eval_batch','2','--eval_every','1','--checkpoint_every','1','--patience','0')
    args.resume=resume
    def identify(a):a.checkpoint_sha256='test-'+backbone
    with patch('network.SAM.sam_seg.build_sam_segmenter',small_model), \
            patch('main_sam.get_nuclei_loaders',fake_nuclei_loaders), \
            patch('main_sam.identify_checkpoint',identify),contextlib.redirect_stdout(io.StringIO()):
        main_sam.run_single_experiment(args,6)
    prefix=path/f'{algorithm}_unseen6_seed0'
    return prefix,json.loads(Path(str(prefix)+'_result.json').read_text())


class UnifiedSelectiveTests(unittest.TestCase):
    def test_shared_defaults_metadata_and_legacy_separation(self):
        for backbone in ('sam','medsam'):
            for alg in SELECTIVE_METHODS:
                args=args_for(alg,backbone);meta=training_metadata(args)
                self.assertEqual(meta['selective']['framework_version'],SELECTIVE_VERSION)
                self.assertEqual(meta['selective']['encoder_candidate_parameters'],85_147_136)
                self.assertEqual(meta['selective']['always_active_parameters'],3_925_733)
                self.assertFalse(meta['selective']['decoder_selection'])
                self.assertEqual(meta['optimizer']['name'],'Adam')
                self.assertEqual(meta['optimizer']['lifecycle'],'persistent_per_client')
                self.assertEqual(meta['optimizer']['schedule'],'none')
                self.assertEqual(meta['selection_metric'],'P_val' if alg=='fedspu_sam' else 'G_val')
                self.assertEqual((args.lr,args.weight_decay,args.max_grad_norm),(1e-4,0,0))
                self.assertEqual(args.input_normalization,backbone)
                for extra in (['--lr','.01'],['--weight_decay','.1'],['--max_grad_norm','1']):
                    with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                        args_for(alg,backbone,*extra)
        self.assertEqual(args_for('fedavglateft_sam').lateft_last_k,6)
        self.assertEqual(args_for('fedspu_sam').spu_target_fraction,.5)
        self.assertEqual(args_for('fedavggps_sam').gps_k,1)
        legacy=main_sam.parse_args(['--recipe','legacy','--alg','fedavglateft_sam','--lr','.01'])
        self.assertEqual(legacy.recipe,'legacy')

    def test_all_three_share_original_forward_and_full_effective_decoder_scope(self):
        with torch.device('meta'):
            baseline=SAMSegmenter(None,num_classes=1)
        state_names=set(baseline.state_dict())
        expected_decoder={n for n,p in baseline.named_parameters() if n.startswith('head.') or
                          (n.startswith('mask_decoder.') and not n.startswith('mask_decoder.iou_prediction_head.'))}
        head_and_decoder_names=[]
        for alg,config in zip(SELECTIVE_METHODS,(configure_late_ft,configure_fedspu,configure_gps)):
            model=config(copy.deepcopy(baseline))
            trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
            self.assertEqual(set(model.state_dict()),state_names)
            actual={n for n in trainable if not n.startswith('image_encoder.blocks.')}
            self.assertEqual(actual,expected_decoder)
            self.assertEqual(sum(trainable[n].numel() for n in actual),3_925_733)
            self.assertTrue(model.mask_decoder.iou_token.weight.requires_grad)
            self.assertTrue(all(not p.requires_grad for p in model.image_encoder.neck.parameters()))
            head_and_decoder_names.append(actual)
            if alg=='fedavglateft_sam':
                self.assertEqual(sum(p.numel() for p in trainable.values()),46_499_301)
                self.assertFalse(any(p.requires_grad for b in model.image_encoder.blocks[:6] for p in b.parameters()))
            elif alg=='fedspu_sam':
                selector=SAMNeuronSelector(model)
                self.assertEqual(selector.active_count+selector.always_count,46_494_689)
            else:
                selector=SAMGPSSelector(model,1)
                self.assertEqual(selector.selected_weight_count+selector.dense_count,4_091_621)

    def test_both_backbones_resume_all_private_masks_and_adam_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in ('sam','medsam'):
                for alg in SELECTIVE_METHODS:
                    with self.subTest(backbone=backbone,method=alg):
                        folder=Path(tmp)/backbone/alg
                        a,full=run(alg,backbone,folder/'full')
                        cls=get_algorithm_class(alg);original=cls.client_train
                        def crash(self,c,loader,r):
                            if r==1:raise RuntimeError('planned interruption')
                            return original(self,c,loader,r)
                        with patch.object(cls,'client_train',crash),self.assertRaisesRegex(RuntimeError,'planned'):
                            run(alg,backbone,folder/'crashed')
                        b,resumed=run(alg,backbone,folder/'crashed',resume=True)
                        for k in ('G_val','P_val','X_val','A_G','A_P','A_U','O_bar','best_round'):
                            self.assertEqual(full[k],resumed[k])
                        for suffix in ('.pth','_last.pth'):
                            ca=torch.load(str(a)+suffix,weights_only=False)
                            cb=torch.load(str(b)+suffix,weights_only=False)
                            if alg=='fedavggps_sam':
                                # Independent selection passes have different wall times.
                                ca['method']['selection_statistics'].pop('seconds')
                                cb['method']['selection_statistics'].pop('seconds')
                            assert_nested(self,ca['method'],cb['method'])
                        state=torch.load(str(b)+'_last.pth',weights_only=False)['method']
                        self.assertEqual(set(state['optimizer_states']),set(range(6)))
                        self.assertIn('optimizer_param_names',state)
                        for opt in state['optimizer_states'].values():
                            self.assertTrue(all(torch.isfinite(s['exp_avg']).all() and s['exp_avg'].dtype==torch.float32 for s in opt['state'].values()))
                        evals=read_jsonl(str(b)+'_evals.jsonl');metric='P_val' if alg=='fedspu_sam' else 'G_val'
                        self.assertEqual(resumed['best_round'],max(evals,key=lambda e:e[metric])['round'])
                        if alg!='fedspu_sam':self.assertEqual(resumed['A_G'],resumed['A_P'])
                        if alg=='fedavggps_sam':
                            self.assertTrue(state['selection_complete'])
                            self.assertEqual(full['efficiency_at_stop']['selection_upload_bytes'],
                                             resumed['efficiency_at_stop']['selection_upload_bytes'])

    def test_retired_methods_are_absent_even_when_historical_results_exist(self):
        retired=('fedcac_sam','fedomg_sam')
        self.assertEqual(len(ALGORITHMS),13)
        for name in retired:
            self.assertNotIn(name,ALGORITHMS)
            self.assertIn(name,LEGACY_ALGORITHMS)
            self.assertNotIn(name,dict(METHOD_ORDER))
        with tempfile.TemporaryDirectory() as tmp:
            for name in retired:
                path=Path(tmp)/name;path.mkdir()
                # Old files need not be parsed or validated for the current table.
                (path/f'{name}_unseen0_seed0_result.json').write_text('historical format')
                (path/f'{name}_unseen0_seed0_evals.jsonl').write_text('historical format')
            self.assertEqual(collect(tmp,0),{})
            self.assertEqual(collect_progress(tmp,0,{}),[])
        table=build_markdown({n:{0:{}} for n in retired},[(n,0,1,None,None) for n in retired],'Current',7)
        for text in retired+('FedCAC','FedOMG'):self.assertNotIn(text,table)
        for name in ('FedAvg＋Late FT','FedSPU','FedAvg+GPS'):self.assertIn(name,table)

    def test_launcher_has_only_three_selective_methods_and_uniform_42_tasks(self):
        env={**os.environ,'SAM_PLAN_ONLY':'1','SAM_PYTHON':sys.executable}
        for k in ('SAM_FLAT_OUTPUT','SAM_SAVE_DIR','SAM_INPUT_NORMALIZATION','SAM_RECIPE'):env.pop(k,None)
        tasks=[]
        all_tasks=[]
        for script in ('run_sam_benchmark.sh','run_medsam_benchmark.sh'):
            command=['bash',script,'0,1','selective','all']
            tasks.extend(json.loads(l) for l in subprocess.check_output(command,cwd=ROOT,env=env,text=True).splitlines())
            all_tasks.extend(json.loads(l) for l in subprocess.check_output(
                ['bash',script,'0','all','all'],cwd=ROOT,env=env,text=True).splitlines())
        self.assertEqual(len(tasks),42)
        self.assertEqual({t['method'] for t in tasks},set(SELECTIVE_METHODS))
        self.assertEqual(len({(t['backbone'],t['method'],t['fold']) for t in tasks}),42)
        for t in tasks:
            args=main_sam.parse_args(t['command'][3:])
            self.assertEqual((args.batch,args.iters,args.eval_every,args.patience,args.min_train_rounds),(4,200,1,40,50))
            self.assertEqual(training_metadata(args)['selective']['framework_version'],SELECTIVE_VERSION)
        self.assertFalse({'fedcac_sam','fedomg_sam'} & {t['method'] for t in tasks})
        self.assertEqual(len(all_tasks),13*2*7)
        self.assertEqual({t['method'] for t in all_tasks},set(ALGORITHMS))

    def test_summary_rejects_mixing_incompatible_selective_frameworks(self):
        records=[{'alg':alg,'training_protocol':training_metadata(args_for(alg))} for alg in SELECTIVE_METHODS]
        _check_training_protocols(records)
        old=copy.deepcopy(records[0]);del old['training_protocol']['selective']['framework_version']
        with self.assertRaisesRegex(ValueError,'Selective framework'):
            _check_training_protocols(records+[old])


if __name__=='__main__':unittest.main()
