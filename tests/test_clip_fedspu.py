"""FedSPU neuron masks, strict coordinate updates, personalized exchange and resume."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset

import main_clip
from alg.CLIP.unified import build_federated_method
from alg.CLIP.unified_fedspu import UnifiedFedSPUCLIP
from network.CLIP.fedspu import FedSPUCLIP,CLIPNeuronSelector
from util.clip.fedspu import PackedMaskedAdamW,FedSPUExchange
from util.clip.federated_efficiency import FederatedCosts
from util.clip.protocol import ROOT
from tests.test_clip_unified import frame,assert_state
from tests.test_clip_unified_prompt import TinyBiomed,TinyOpenAI,Tokenizer


def args_for(backbone='biomedclip',*extra):
    return main_clip.parse_args(['--alg','fedspu','--backbone',backbone,'--device','cpu','--num_workers','0',
        '--batch','2','--eval_batch','2','--rounds','3','--checkpoint_every','1','--patience','0','--min_train_rounds','0',*extra])


def model_for(args):
    torch.manual_seed(args.seed)
    return FedSPUCLIP(TinyBiomed() if args.backbone=='biomedclip' else TinyOpenAI(),
                      Tokenizer(256 if args.backbone=='biomedclip' else 77),args)


class FedSPUMaskTests(unittest.TestCase):
    def test_packed_adamw_matches_active_reference_and_freezes_inactive_weight_decay(self):
        p=nn.Parameter(torch.arange(12,dtype=torch.float32).reshape(3,4)/10)
        mask=torch.tensor([[1,0,0,1],[0,1,0,0],[1,0,1,0]],dtype=torch.bool)
        frozen=p.detach()[~mask].clone();reference=nn.Parameter(p.detach()[mask].clone())
        expected=torch.optim.AdamW([reference],lr=.01,betas=(.9,.999),eps=1e-4,weight_decay=.1)
        actual=PackedMaskedAdamW({'weight':p},{'weight':mask},.01,.1)
        for i in range(3):
            p.grad=torch.full_like(p,1000.);p.grad[mask]=torch.arange(mask.sum(),dtype=torch.float32)+i
            reference.grad=p.grad[mask].clone();expected.step();expected.zero_grad(set_to_none=True)
            actual.step()
            torch.testing.assert_close(p[mask],reference,rtol=0,atol=0)
            torch.testing.assert_close(p[~mask],frozen,rtol=0,atol=0)
        state=next(iter(actual.optimizer.state.values()))
        self.assertEqual(state['exp_avg'].numel(),int(mask.sum()))
        self.assertEqual(int(state['step']),3)

    def test_native_scope_mask_shapes_and_original_forward_on_both_backbones(self):
        digests=[]
        for backbone in ('biomedclip','openai_clip'):
            args=args_for(backbone);model=model_for(args);selector=CLIPNeuronSelector(model,.5)
            selection=selector.sample(torch.Generator().manual_seed(3));selector.validate(selection)
            masks=selector.masks(selection);digests.append(selector.digest(selection))
            self.assertEqual(sum(int(m.sum()) for m in masks.values()),selector.active_count)
            self.assertLess(selector.active_count,selector.candidate_count*.3)
            x=torch.randn(2,3,8,8);model.eval()
            with torch.no_grad():
                expected=model.backbone.logit_scale.exp()*model.backbone.encode_image(x,normalize=True)@model.text_features.T
                torch.testing.assert_close(model(x),expected,rtol=0,atol=0)
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
            self.assertEqual(set(parameters),set(selector.shapes))
            optimizer=PackedMaskedAdamW(parameters,masks,.001)
            F.cross_entropy(model(x),torch.tensor([0,1])).backward();optimizer.step()
            for name,p in model.named_parameters():
                if name in masks:torch.testing.assert_close(p[~masks[name]],before[name][~masks[name]],rtol=0,atol=0)
                else:
                    self.assertFalse(p.requires_grad);self.assertIsNone(p.grad)
                    torch.testing.assert_close(p,before[name],rtol=0,atol=0)
        self.assertEqual(digests[0],digests[1])


class FedSPUExchangeTests(unittest.TestCase):
    def test_contributor_weighting_uncovered_history_and_partial_broadcast(self):
        args=args_for();model=model_for(args);selector=CLIPNeuronSelector(model,.5)
        initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        exchange=FedSPUExchange(initial,selector,{0:.25,1:.75},0)
        masks={c:selector.masks(s) for c,s in exchange.masks.items()};updates={}
        for c in (0,1):
            updates[c]={n:torch.where(masks[c][n],torch.full_like(v,2.+4*c),v) for n,v in initial.items()}
            exchange.collect(c,updates[c])
        old_hist=copy.deepcopy(exchange.clients);exchange.aggregate()
        for name,value in initial.items():
            a,b=masks[0][name],masks[1][name];expected=value.clone()
            expected[a&~b]=2.;expected[b&~a]=6.;expected[a&b]=5.
            torch.testing.assert_close(exchange.server[name],expected,rtol=0,atol=0)
        for c in (0,1):
            for name,mask in selector.masks(exchange.masks[c]).items():
                torch.testing.assert_close(exchange.clients[c][name][mask],exchange.server[name][mask],rtol=0,atol=0)
                torch.testing.assert_close(exchange.clients[c][name][~mask],old_hist[c][name][~mask],rtol=0,atol=0)
        for up,down in exchange.payloads().values():
            self.assertEqual(up,selector.active_count*4+selector.index_bytes(exchange.masks[0]))
            self.assertEqual(up,down)
        restored=FedSPUExchange(initial,selector,{0:.25,1:.75},0)
        restored.load_state_dict(exchange.state_dict());assert_state(self,restored.state_dict(),exchange.state_dict())

    def test_aggregation_matches_supplied_reference_on_packed_two_layer_example(self):
        path=ROOT/'archive/reference/SAM/code/Selective/FedSPU/CIFAR10/util.py'
        tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='spu_aggregation')
        def aggregate(values):
            total=sum(n for _,n in values)
            return [sum(np.asarray(p[i])*n for p,n in values)/total for i in range(len(values[0][0]))]
        env={'np':np,'List':list,'FitRes':object,'parameters_to_ndarrays':lambda p:p,'aggregate':aggregate,'deepcopy':copy.deepcopy,
             'NUM_CHANNELS':2,'CLASSES':4,'Learnable_Params':['w0','w1'],'FILTER_PARAMS':['w0','w1']}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
        initial={'w0':torch.arange(6,dtype=torch.float32).reshape(3,2),'w1':torch.arange(12,dtype=torch.float32).reshape(4,3)}
        class Selector:
            active_count=8;candidate_count=18;rate=.5
            def sample(self,g):return {'w0':[0,2],'w1':[1,3]}
            def masks(self,s):
                a=torch.zeros(3,2,dtype=torch.bool);a[s['w0']]=True
                b=torch.zeros(4,3,dtype=torch.bool)
                for row in s['w1']:b[row,s['w0']]=True
                return {'w0':a,'w1':b}
            def digest(self,s):return str(s)
        selector=Selector();exchange=FedSPUExchange(initial,selector,{0:.25,1:.75},0)
        exchange.masks={0:{'w0':[0,2],'w1':[1,3]},1:{'w0':[1,2],'w1':[0,3]}}
        reference=[]
        for c in (0,1):
            selection=exchange.masks[c];masks=selector.masks(selection)
            update={n:torch.where(m,torch.full_like(initial[n],float(2+4*c)),initial[n]) for n,m in masks.items()}
            packed=[update['w0'][selection['w0']].numpy(),update['w1'][selection['w1']][:,selection['w0']].numpy()]
            reference.append(SimpleNamespace(parameters=packed,num_examples=1 if c==0 else 3,metrics={'drop_info':selection}))
            exchange.collect(c,update)
        expected=env['spu_aggregation'](reference,[v.numpy().copy() for v in initial.values()])
        exchange.aggregate()
        for name,value in zip(initial,expected):np.testing.assert_allclose(exchange.server[name].numpy(),value,rtol=0,atol=0)

    def test_full_neuron_fraction_collapses_to_fedavg_broadcast(self):
        args=args_for('openai_clip','--spu_neuron_fraction','1');model=model_for(args);selector=CLIPNeuronSelector(model,1)
        initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        exchange=FedSPUExchange(initial,selector,{0:.3,1:.7},0)
        for c in (0,1):exchange.collect(c,{n:torch.full_like(v,float(c)) for n,v in initial.items()})
        exchange.aggregate()
        for c in (0,1):assert_state(self,exchange.clients[c],exchange.server)
        self.assertEqual(selector.active_count,selector.candidate_count)
        self.assertEqual(selector.index_bytes(exchange.masks[0]),0)


class FedSPUIntegrationTests(unittest.TestCase):
    def test_optimizer_restarts_but_cosine_steps_and_private_masks_persist(self):
        args=args_for();method=build_federated_method(args,{0:2,1:2},model_for(args),{})
        loader={c:DataLoader(TensorDataset(torch.randn(2,3,8,8),torch.tensor([c,c])),batch_size=2,generator=torch.Generator()) for c in (0,1)}
        steps=[];original=PackedMaskedAdamW.step
        def record(opt):
            result=original(opt);steps.append(int(next(iter(opt.optimizer.state.values()))['step']));return result
        with patch.object(PackedMaskedAdamW,'step',record):
            for r in range(3):
                for c in loader:method.client_train(c,loader[c],r)
                method.aggregate()
        self.assertEqual(steps,[1]*6);self.assertEqual(method.steps,{0:3,1:3})
        self.assertEqual(method.learning_rate(0),0.)
        private=copy.deepcopy(method.private);masks=copy.deepcopy(method.exchange.masks)
        method.global_model();method.personal_model(0)
        assert_state(self,private,method.private);assert_state(self,masks,method.exchange.masks)
        costs=FederatedCosts(method).snapshot()
        self.assertEqual(costs['trainable_parameters'],method.selector.active_count)
        self.assertEqual(costs['parameter_activity']['candidate_parameters'],method.selector.candidate_count)
        self.assertGreater(costs['parameter_activity']['cumulative_global_union'],method.selector.active_count)

    def test_both_backbones_resume_identically_and_select_P_validation(self):
        data=frame();meta={'assignments_sha256':'fixture'}
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in ('biomedclip','openai_clip'):
                args=args_for(backbone);args.unseen=5;args.output=Path(tmp)/backbone/'full'
                full=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                args.output=Path(tmp)/backbone/'resume';original=UnifiedFedSPUCLIP.client_train
                def interrupt(self,c,loader,r):
                    if r==1:raise RuntimeError('planned interruption')
                    return original(self,c,loader,r)
                with patch.object(UnifiedFedSPUCLIP,'client_train',interrupt),self.assertRaisesRegex(RuntimeError,'planned'):
                    main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                args.resume=True;restored=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                for key in ('G','P','U','O','best_round','selection_score'):self.assertEqual(full[key],restored[key])
                a=torch.load(full['best_checkpoint'],weights_only=False);b=torch.load(restored['best_checkpoint'],weights_only=False)
                assert_state(self,a['method'],b['method'])
                self.assertEqual(restored['selection_metric'],'P_val')
                self.assertEqual(len((args.output/'selection.jsonl').read_text().splitlines()),3)
                self.assertEqual(restored['efficiency_at_stop']['communication_bytes'],full['efficiency_at_stop']['communication_bytes'])

    def test_legacy_entry_preserves_post_broadcast_histories_and_state(self):
        from alg.CLIP.fedspu import fedspu
        from main_leave_one_out import parse_args
        args=parse_args(['--alg','fedspu','--device','cpu','--iters','3']);args.n_clients=3;args.unseen_client=2
        server=model_for(args_for());server.full_biomedclip_params=server.reference_params
        clients=[copy.deepcopy(server) for _ in range(3)]
        with patch('alg.CLIP.fedspu.modelsel',return_value=(server,clients,[.5,.5,0.])):method=fedspu(args)
        loaders=[DataLoader(TensorDataset(torch.randn(n,3,8,8),torch.zeros(n,dtype=torch.long)),batch_size=2) for n in (2,4)]+[None]
        method.attach_train_loaders(loaders)
        for c in (0,1):method.client_train(c,loaders[c],0)
        method.server_aggre();saved=copy.deepcopy(method.clip_checkpoint_state_dict())
        method.load_clip_checkpoint_state_dict(saved)
        assert_state(self,saved,method.clip_checkpoint_state_dict())
        self.assertEqual(method.client_weight,[1/3,2/3,0.])
        self.assertEqual(method.optimizers,[None]*3)
        from util.clip.evaluation import save_last_checkpoint,load_resume
        from util.clip.efficiency import CLIPEfficiencyTracker
        tracker=CLIPEfficiencyTracker(method,[0,1]);tracker.complete_round()
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'fedspu.pth')
            save_last_checkpoint(method,path,1,[0.]*3,[0.]*3,0,None,tracker=tracker)
            fresh=model_for(args_for());fresh.full_biomedclip_params=fresh.reference_params
            copies=[copy.deepcopy(fresh) for _ in range(3)]
            with patch('alg.CLIP.fedspu.modelsel',return_value=(fresh,copies,[.5,.5,0.])):other=fedspu(args)
            other.attach_train_loaders(loaders);other_tracker=CLIPEfficiencyTracker(other,[0,1])
            self.assertEqual(load_resume(other,path,tracker=other_tracker)['start_iter'],1)
            assert_state(self,other.clip_checkpoint_state_dict(),method.clip_checkpoint_state_dict())
            self.assertEqual(other_tracker.snapshot()['overall']['deployed_trainable_params'],method.selector.active_count)

    def test_learning_rate_search_uses_P_and_tests_only_after_all_trials(self):
        finished=[];tested=[]
        def score(method,loaders):
            if method.completed_rounds==1:finished.append(method.args.lr)
            personal=.8 if method.args.lr==2e-5 else .2
            return {'G_val':.1 if personal==.8 else .9,'P_val':personal,'details':{}}
        def final_test(method,*loaders):
            self.assertEqual(len(finished),3);tested.append(method.args.lr)
            return {'G':.3,'P':.7,'U':.4,'O':1.4/3,'details':{}}
        with tempfile.TemporaryDirectory() as tmp:
            args=args_for('openai_clip','--rounds','1','--search');args.unseen=5;args.output=Path(tmp)
            with patch('main_clip.validate',score),patch('main_clip.test_capabilities',final_test):
                result=main_clip.run_experiment(args,frame(),{'assignments_sha256':'fixture'},{'fixture':True},model_for)
            self.assertEqual(tested,[2e-5]);self.assertEqual(result['search']['selected_multiplier'],1.)
            self.assertEqual(result['search']['test_evaluations'],1)

    def test_active_roster_and_unified_plan(self):
        from util.clip.methods import CLIP_METHODS
        from tools.clip.run_clip_unified import make_plan
        self.assertEqual([r[0] for r in CLIP_METHODS if r[3]=='Selective'],['lastkblocks','fedspu','clipast'])
        self.assertFalse((ROOT/'alg/CLIP/fedselect.py').exists())
        args=SimpleNamespace(method='fedspu',backbones='both',fold='all',output_root=Path('/unused'),seed=0,
                             python='python',data_root=Path('/data'),assets=Path('/assets'),single_lr=False)
        plan=make_plan(args);self.assertEqual(len(plan),12);self.assertEqual(sum(t['trials'] for t in plan),36)


if __name__=='__main__':unittest.main()
