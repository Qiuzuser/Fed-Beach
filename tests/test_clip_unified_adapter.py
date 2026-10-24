"""GA reference equivalence, Adapter gradients, privacy and round-boundary state."""
import copy
import importlib.util
import json
import struct
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

import main_clip
from alg.CLIP.unified import UnifiedFederatedCLIP
from network.CLIP.unified_adapter import UnifiedAdapterCLIP,contrastive_loss,class_kl,fused_probabilities
from tests.test_clip_unified import assert_state,frame
from tests.test_clip_unified_prompt import TinyBiomed,TinyOpenAI,Tokenizer
from util.clip.protocol import ADAPTER_METHODS,ROOT
from util.common.generalization_adjustment import adjust_ga_weights,ga_step
from util.clip.fedmedclip_codec import pack_fam,unpack_fam
from tools.clip.run_clip_unified import make_plan


def args_for(method='fedclip',backbone='biomedclip',*extra):
    return main_clip.parse_args(['--alg',method,'--backbone',backbone,'--device','cpu','--num_workers','0',
        '--batch','2','--eval_batch','2','--rounds','3','--checkpoint_every','1','--patience','0','--min_train_rounds','0',*extra])


def model_for(args):
    torch.manual_seed(args.seed)
    native=TinyBiomed() if args.backbone=='biomedclip' else TinyOpenAI()
    return UnifiedAdapterCLIP(native,Tokenizer(256 if args.backbone=='biomedclip' else 77),args)


class GAReferenceTests(unittest.TestCase):
    def test_matches_released_three_client_accuracy_branch_and_five_client_extension(self):
        path=ROOT/'archive/reference/SAM/code/Adapter/FedDG-GA/utils/weight_adjust.py'
        spec=importlib.util.spec_from_file_location('official_ga',path);reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
        rng=np.random.default_rng(0)
        for _ in range(20):
            values=rng.dirichlet(np.ones(3));before={c:float(rng.random()) for c in range(3)}
            after={c:float(rng.random()) for c in range(3)};weights=dict(enumerate(values))
            expected=reference.refine_weight_dict_by_GA(dict(weights),{c:{'acc':v} for c,v in before.items()},
                {c:{'acc':v} for c,v in after.items()},.2,'acc')
            actual=adjust_ga_weights(weights,before,after,.2)
            np.testing.assert_allclose(list(actual.values()),list(expected.values()),rtol=1e-14,atol=1e-14)
        weights={c:.2 for c in range(5)};before={c:.5 for c in weights};after={**before,0:.3,1:.7}
        self.assertEqual(adjust_ga_weights(weights,before,before,.2),weights)
        result=adjust_ga_weights(weights,before,after,.2)
        self.assertAlmostEqual(result[0],.24);self.assertAlmostEqual(result[1],.16)
        self.assertAlmostEqual(ga_step(.2,0,200),.201)
        self.assertEqual(adjust_ga_weights(weights,before,{c:1. for c in weights},100),weights)
        with self.assertRaises(ValueError):adjust_ga_weights(weights,{0:.1},after,.2)

    def test_feedback_changes_next_round_and_is_restored(self):
        args=args_for('fedclipga');method=UnifiedFederatedCLIP(args,{0:2,1:4},model_for(args),{})
        self.assertEqual(method.weights,{0:.5,1:.5})
        loaders={c:DataLoader(TensorDataset(torch.randn(n,3,8,8),torch.full((n,),c)),batch_size=2,
                             generator=torch.Generator()) for c,n in ((0,2),(1,4))}
        for round_idx in range(2):
            used=dict(method.weights);local={}
            for c in loaders:
                method.client_train(c,loaders[c],round_idx);local[c]=method.trainable_state()
                method.observe_ga_before(c,{0:.9,1:.4}[c])
            method.aggregate()
            for key,p in method.shared.items():
                torch.testing.assert_close(p,local[0][key]*used[0]+local[1][key]*used[1])
            with self.assertRaises(RuntimeError):method.state_dict()
            feedback=method.finish_ga(round_idx,{0:.7,1:.6})
            self.assertEqual(feedback['weights_used'],used)
            self.assertGreater(method.weights[0],used[0])
            for client,packet in method.ga_feedback_packets().items():
                self.assertEqual(len(packet),16)
                self.assertEqual(struct.unpack('<dd',packet),
                                 (feedback['before_val_bacc'][client],feedback['after_val_bacc'][client]))
            clone=UnifiedFederatedCLIP(args,{0:2,1:4},model_for(args),{})
            clone.load_state_dict(method.state_dict());assert_state(self,clone.state_dict(),method.state_dict())


class AdapterModelTests(unittest.TestCase):
    def test_native_backbones_are_frozen_and_fedclip_ga_initialization_matches(self):
        for backbone in ('biomedclip','openai_clip'):
            paired=None
            for method in ADAPTER_METHODS:
                args=args_for(method,backbone);model=model_for(args).train()
                self.assertFalse(any(m.training for m in model.backbone.modules()))
                if method!='fedmedclip':
                    if paired is None:paired=copy.deepcopy(model.img_adap.state_dict())
                    else:assert_state(self,paired,model.img_adap.state_dict())
                loss,parts=model.training_objective(torch.randn(4,3,8,8),torch.tensor([0,0,1,2]),args)
                self.assertTrue(torch.isfinite(loss));loss.backward()
                for name,p in model.named_parameters():
                    if name.startswith('backbone.'):
                        self.assertFalse(p.requires_grad);self.assertIsNone(p.grad)
                    else:self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())

    def test_original_losses_and_entropy_fusion_match_existing_fedmedclip(self):
        from alg.CLIP.fedclip import fedclip_contrastive_loss
        from alg.CLIP.fedmedclip import fedmedclip_objective,ensemble_probabilities
        logits=torch.randn(4,8,requires_grad=True);private=torch.randn(4,8,requires_grad=True);labels=torch.tensor([0,0,1,2])
        torch.testing.assert_close(contrastive_loss(logits,labels),fedclip_contrastive_loss(logits,labels))
        expected=fedmedclip_objective(logits,private,labels,torch.tensor(2.))[0]
        actual=contrastive_loss(2*logits,labels)+torch.nn.functional.cross_entropy(private,labels)+.02*(class_kl(logits,private)+class_kl(private,logits))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(fused_probabilities(logits,private),ensemble_probabilities(logits,private),rtol=0,atol=0)

    def test_fedmedclip_private_bn_and_parameters_survive_broadcast_and_codec(self):
        args=args_for('fedmedclip');method=UnifiedFederatedCLIP(args,{0:2,1:4},model_for(args),{})
        loaders={c:DataLoader(TensorDataset(torch.randn(n,3,8,8),torch.full((n,),c)),batch_size=2,
                             generator=torch.Generator()) for c,n in ((0,2),(1,4))}
        uploads={}
        for c in loaders:
            method.client_train(c,loaders[c],0)
            values={n:p for n,p in method.trainable_state().items() if n.startswith('fea_attn.')}
            uploads[c]=unpack_fam(pack_fam(values),values)
            self.assertEqual(method.private_buffers[c]['bn1.num_batches_tracked'].item(),len(loaders[c]))
        private=copy.deepcopy(method.private);buffers=copy.deepcopy(method.private_buffers)
        expected={n:(uploads[0][n]+uploads[1][n])/2 for n in uploads[0]}
        expected=unpack_fam(pack_fam(expected),expected)
        method.aggregate();assert_state(self,method.shared,expected)
        method.global_model();self.assertFalse(method.model.personal)
        for c in loaders:
            method.personal_model(c)
            assert_state(self,method.model.private_buffer_state(),buffers[c])
        assert_state(self,method.private,private)
        self.assertEqual(method.payloads(evaluation=True),{0:(0,0),1:(0,0)})
        self.assertTrue(all(up>0 and down>0 for up,down in method.payloads().values()))

    def test_singleton_tail_is_disclosed_and_does_not_advance_adam(self):
        for name in ('fedclip','fedmedclip'):
            args=args_for(name);method=UnifiedFederatedCLIP(args,{0:3},model_for(args),{})
            loader=DataLoader(TensorDataset(torch.randn(3,3,8,8),torch.tensor([0,1,0])),batch_size=2,generator=torch.Generator())
            for r in range(3):
                row=method.client_train(0,loader,r);method.aggregate()
                self.assertEqual((row['images'],row['skipped_singleton_samples'],row['updates']),(2,1,1))
            self.assertEqual(method.steps[0],3)
            self.assertTrue(all(int(state['step'])==3 for state in method.optimizer_states[0]['state'].values()))


class AdapterIntegrationTests(unittest.TestCase):
    def test_complete_resume_matches_uninterrupted_for_six_cases(self):
        data=frame();meta={'assignments_sha256':'fixture'}
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in ('biomedclip','openai_clip'):
                for name in ADAPTER_METHODS:
                    with self.subTest(backbone=backbone,method=name):
                        args=args_for(name,backbone);args.unseen=5;args.output=Path(tmp)/backbone/name/'full'
                        full=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        args.output=Path(tmp)/backbone/name/'resume';original=UnifiedFederatedCLIP.client_train
                        def interrupt(self,c,loader,r):
                            if r==1:raise RuntimeError('planned interruption')
                            return original(self,c,loader,r)
                        with patch.object(UnifiedFederatedCLIP,'client_train',interrupt),self.assertRaisesRegex(RuntimeError,'planned'):
                            main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        args.resume=True;restored=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        for key in ('G','P','U','O','best_round','selection_score'):self.assertEqual(full[key],restored[key])
                        assert_state(self,torch.load(full['best_checkpoint'],weights_only=False)['method'],
                                     torch.load(restored['best_checkpoint'],weights_only=False)['method'])
                        self.assertEqual(restored['selection_metric'],'P_val' if name=='fedmedclip' else 'G_val')
                        if name=='fedclipga':
                            self.assertEqual(len((args.output/'ga_feedback.jsonl').read_text().splitlines()),3)
                            for item in (full,restored):
                                self.assertEqual(item['efficiency_at_stop']['ga_feedback_upload_bytes'],3*5*16)
                                self.assertEqual(item['efficiency_at_stop']['evaluation_upload_bytes'],3*5*16)
                                self.assertEqual(item['efficiency_at_best']['ga_feedback_upload_bytes'],item['best_round']*5*16)
                        if name=='fedmedclip':
                            private_stats=restored['efficiency_at_stop']['private_auxiliary_state_per_client']
                            self.assertTrue(all(v=={'elements':51,'bytes':216} for v in private_stats.values()))
                            self.assertEqual(restored['efficiency_at_stop']['fixed_auxiliary_tensor_bytes'],8*8*4)

    def test_ga_feedback_is_counted_each_round_even_when_selection_is_less_frequent(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=args_for('fedclipga','openai_clip','--eval_every','3');args.unseen=5;args.output=Path(tmp)
            result=main_clip.run_trial(args,frame(),{'assignments_sha256':'fixture'},{'fixture':True},model_for)
            feedback=[json.loads(line) for line in (args.output/'ga_feedback.jsonl').read_text().splitlines()]
            self.assertEqual([r['feedback_upload_bytes'] for r in feedback],[80,80,80])
            self.assertEqual(len((args.output/'validation.jsonl').read_text().splitlines()),1)
            stats=result['efficiency_at_stop']
            self.assertEqual(stats['ga_feedback_upload_bytes'],240)
            self.assertEqual(stats['communication_bytes'],stats['training_upload_bytes']+stats['training_download_bytes']+240)
            self.assertEqual(stats['completed_rounds'],3)

    def test_active_adapter_roster_and_both_launchers_exclude_retired_method(self):
        from util.clip.methods import CLIP_METHODS
        from main_leave_one_out import parse_args
        from alg.CLIP import algs
        self.assertEqual({row[0] for row in CLIP_METHODS if row[3]=='Adapter'},set(ADAPTER_METHODS))
        self.assertNotIn('clipadapter',algs.ALGORITHMS)
        self.assertFalse((ROOT/'alg/CLIP/clipadapter.py').exists())
        self.assertEqual(parse_args(['--alg','fedclipga']).ga_step_size,.2)
        args=SimpleNamespace(method='adapter',backbones='both',fold='all',output_root=Path('/unused'),seed=0,
            python='python',data_root=Path('/data'),assets=Path('/assets'),single_lr=False)
        plan=make_plan(args);self.assertEqual(len(plan),36);self.assertEqual(sum(t['trials'] for t in plan),108)

    def test_legacy_ga_entry_runs_and_restores_dynamic_weights(self):
        from main_leave_one_out import parse_args
        from alg.CLIP.fedclipga import fedclipga
        args=parse_args(['--alg','fedclipga','--device','cpu','--iters','3']);args.n_clients=3;args.unseen_client=2
        server=nn.Linear(4,8);models=[copy.deepcopy(server) for _ in range(3)]
        loaders=[DataLoader(TensorDataset(torch.randn(4,4),torch.tensor([0,1,0,1])),batch_size=2) for _ in range(3)]
        with patch('alg.CLIP.fedclip.modelsel',return_value=(server,models,[.5,.5,0.])):method=fedclipga(args)
        method.attach_eval_loaders(loaders,loaders)
        for c in (0,1):method.client_train(c,loaders[c],0)
        method.server_aggre();state=copy.deepcopy(method.clip_checkpoint_state_dict())
        self.assertEqual(method.completed_rounds,1);self.assertEqual(method.last_feedback['validation_evaluations'],4)
        method.load_clip_checkpoint_state_dict(state);self.assertEqual(method.client_weight,state['weights'])


if __name__=='__main__':unittest.main()
