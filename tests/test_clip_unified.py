"""Dual-backbone unified protocol: actual attention injection and state boundaries."""
import copy
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as VF

import main_clip
from alg.CLIP.unified import UnifiedFederatedCLIP
from datautil.clip.clip_unified import ISICTransform,make_loaders
from network.CLIP.unified import UnifiedCLIP
from network.CLIP.unified_lora import WeightResidual,pego_penalties
from util.clip.metrics import evaluate
from util.clip.protocol import FULL_LORA_METHODS as METHODS,MEAN,STD


class Attention(nn.Module):
    def __init__(self,kind,d=8):
        super().__init__();self.kind=kind
        if kind=='fused':self.qkv=nn.Linear(d,3*d)
        else:
            self.query=nn.Linear(d,d);self.key=nn.Linear(d,d);self.value=nn.Linear(d,d)
        self.proj=nn.Linear(d,d)
    def forward(self,x):
        q,k,v=self.qkv(x).chunk(3,-1) if self.kind=='fused' else (self.query(x),self.key(x),self.value(x))
        return self.proj(torch.softmax(q@k.transpose(-1,-2)/math.sqrt(x.shape[-1]),-1)@v)


class Block(nn.Module):
    def __init__(self,kind):
        super().__init__();self.norm=nn.LayerNorm(8);self.mlp=nn.Linear(8,8);self.drop=nn.Dropout(.2)
        if kind=='bert':
            self.attention=nn.Module();self.attention.self=Attention('separate')
        elif kind=='openai':self.attn=nn.MultiheadAttention(8,2,dropout=.2,batch_first=True)
        else:self.attn=Attention('fused')
        self.kind=kind
    def forward(self,x):
        z=self.norm(x)
        if self.kind=='bert':z=self.attention.self(z)
        elif self.kind=='openai':z=self.attn(z,z,z,need_weights=False)[0]
        else:z=self.attn(z)
        return x+self.drop(z)+self.drop(self.mlp(self.norm(x)))


class TinyNative(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;self.logit_scale=nn.Parameter(torch.tensor(1.7))
        self.visual=nn.Module();self.visual.patch=nn.Linear(3,8);self.visual.projection=nn.Linear(8,4,bias=False)
        self.embedding=nn.Embedding(64,8);self.text_projection=nn.Linear(8,4,bias=False)
        if name=='biomedclip':
            self.visual.trunk=nn.Module();self.visual.trunk.blocks=nn.ModuleList(Block('fused') for _ in range(12))
            self.text=nn.Module();self.text.transformer=nn.Module();self.text.transformer.encoder=nn.Module()
            self.text.transformer.encoder.layer=nn.ModuleList(Block('bert') for _ in range(12))
        else:
            self.visual.transformer=nn.Module();self.visual.transformer.resblocks=nn.ModuleList(Block('openai') for _ in range(12))
            self.transformer=nn.Module();self.transformer.resblocks=nn.ModuleList(Block('openai') for _ in range(12))
    def encode_image(self,images,normalize=True):
        x=F.adaptive_avg_pool2d(images,(2,2)).flatten(2).transpose(1,2);x=self.visual.patch(x)
        blocks=self.visual.trunk.blocks if self.name=='biomedclip' else self.visual.transformer.resblocks
        for block in blocks:x=block(x)
        x=self.visual.projection(x.mean(1));return F.normalize(x,dim=-1) if normalize else x
    def encode_text(self,tokens,normalize=True):
        x=self.embedding(tokens[:,:3])
        blocks=self.text.transformer.encoder.layer if self.name=='biomedclip' else self.transformer.resblocks
        for block in blocks:x=block(x)
        x=self.text_projection(x[:,0]);return F.normalize(x,dim=-1) if normalize else x


def tokenizer_for(name):
    def tokenize(text):
        tokens=torch.zeros(len(text),256 if name=='biomedclip' else 77,dtype=torch.long)
        tokens[:,0]=1;tokens[:,1]=torch.arange(len(text))+2;tokens[:,2]=63
        return tokens
    return tokenize


def tiny_model(args):
    torch.manual_seed(args.seed)
    return UnifiedCLIP(TinyNative(args.backbone),tokenizer_for(args.backbone),args.backbone,args.alg,args.seed)


def args_for(method='fedavglora',backbone='openai_clip',*extra):
    return main_clip.parse_args(['--alg',method,'--backbone',backbone,'--device','cpu','--num_workers','0',
                                '--batch','2','--eval_batch','2','--rounds','3','--checkpoint_every','1',
                                '--patience','0','--min_train_rounds','0',*extra])


def assert_state(test,a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        test.assertEqual(set(a),set(b))
        for k in a:assert_state(test,a[k],b[k])
    elif isinstance(a,(list,tuple)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):assert_state(test,x,y)
    else:test.assertEqual(a,b)


def frame():
    rows=[]
    for client in range(6):
        for split,count in [('train',2),('validation',1),('test',1)]:
            for i in range(count):
                array=np.arange(9*13*3,dtype=np.uint8).reshape(9,13,3)+client
                stream=io.BytesIO();Image.fromarray(array).save(stream,format='PNG')
                name=f'{client}_{split}_{i}'
                rows.append({'center':client,'split':split,'image_id':name,'label':client,
                             'image':{'bytes':stream.getvalue(),'path':name+'.png'}})
    return pd.DataFrame(rows)


class UnifiedModelTests(unittest.TestCase):
    def test_native_qkv_initial_equivalence_paired_factors_scope_and_dropout(self):
        for name in ('biomedclip','openai_clip'):
            torch.manual_seed(8);native=TinyNative(name).eval();tokens=tokenizer_for(name)(list(range(8)))
            x=torch.randn(2,3,8,8)
            with torch.no_grad():expected=native.logit_scale.exp()*native.encode_image(x)@native.encode_text(tokens).T
            factors=None
            for method in METHODS[1:]:
                model=UnifiedCLIP(copy.deepcopy(native),tokenizer_for(name),name,method,12)
                model.train()
                self.assertEqual(len(model.lora_entries),72)
                self.assertEqual(tuple(model.class_tokens.shape),(8,256 if name=='biomedclip' else 77))
                self.assertTrue(all(not m.training for m in model.backbone.modules() if isinstance(m,nn.Dropout)))
                self.assertFalse(model.backbone.logit_scale.requires_grad)
                torch.testing.assert_close(model(x),expected,rtol=1e-6,atol=1e-6)
                current=[torch.cat([g.lora_A for g in e['residual'].groups],0).detach().clone() for e in model.lora_entries]
                if factors is None:factors=current
                else:
                    for a,b in zip(factors,current):torch.testing.assert_close(a,b,rtol=0,atol=0)
                frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-4,weight_decay=.01)
                F.cross_entropy(model(x),torch.tensor([0,1])).backward();opt.step()
                for n,p in model.named_parameters():
                    if n in frozen:torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
                    else:self.assertTrue('lora_A' in n or 'lora_B' in n)
                self.assertTrue(any(bool(g.lora_B.abs().sum()) for e in model.lora_entries for g in e['residual'].groups))

    def test_native_multihead_attention_outputs_and_gradients_match_explicit_qkv(self):
        torch.manual_seed(3);attn=nn.MultiheadAttention(8,2,batch_first=True)
        residual=WeightResidual((24,8),True,1,torch.Generator().manual_seed(4))
        from torch.nn.utils import parametrize
        original=copy.deepcopy(attn)
        attn.requires_grad_(False);parametrize.register_parametrization(attn,'in_proj_weight',residual)
        x=torch.randn(2,4,8)
        torch.testing.assert_close(attn(x,x,x)[0],original(x,x,x)[0],rtol=0,atol=0)
        for part in residual.projections:nn.init.normal_(part.groups[0].lora_B,std=.01)
        weight=original.in_proj_weight+torch.cat([p.delta() for p in residual.projections])
        y=F.multi_head_attention_forward(x.transpose(0,1),x.transpose(0,1),x.transpose(0,1),8,2,
           weight,original.in_proj_bias,None,None,False,0,original.out_proj.weight,original.out_proj.bias,
           training=False,need_weights=False)[0].transpose(0,1)
        torch.testing.assert_close(attn(x,x,x,need_weights=False)[0],y)
        y.sum().backward()
        self.assertTrue(all(p.grad is not None for p in residual.parameters()))

    def test_pego_regularization_uses_all_projections_and_native_weights(self):
        args=args_for('fedpego');model=tiny_model(args)
        for entry in model.lora_entries:
            for group in entry['residual'].groups:nn.init.normal_(group.lora_B,std=.01)
        p,d=pego_penalties(model.lora_entries)
        p_ref=d_ref=0
        for e in model.lora_entries:
            w=getattr(e['owner'].parametrizations,e['attribute']).original
            if e['fused']:w=w.chunk(3)[e['index']]
            deltas=[g.lora_B@g.lora_A for g in e['residual'].groups]
            p_ref=p_ref+sum((w@v.T).abs().sum() for v in deltas)
            d_ref=d_ref+sum((deltas[i]@deltas[j].T).abs().sum() for i in range(4) for j in range(i+1,4))
        torch.testing.assert_close(p,p_ref);torch.testing.assert_close(d,d_ref)
        (p+d).backward()
        self.assertTrue(all(p.grad is not None for n,p in model.named_parameters() if p.requires_grad))

    def test_full_finetuning_trains_both_original_towers_and_temperature(self):
        args=args_for('fedavg');model=tiny_model(args);model.train()
        self.assertFalse(model.lora_entries)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        F.cross_entropy(model(torch.randn(2,3,8,8)),torch.tensor([0,1])).backward()
        self.assertIsNotNone(model.backbone.logit_scale.grad)
        self.assertIsNotNone(model.backbone.embedding.weight.grad)
        self.assertIsNotNone(model.backbone.visual.patch.weight.grad)


class UnifiedDataTests(unittest.TestCase):
    def test_resize_normalization_and_augmentation_rng_are_explicit(self):
        image=Image.fromarray(np.arange(11*17*3,dtype=np.uint8).reshape(11,17,3))
        expected=VF.normalize(VF.to_tensor(VF.resize(image,[224,224],InterpolationMode.BICUBIC,antialias=True)),MEAN,STD)
        torch.testing.assert_close(ISICTransform(False)(image),expected,rtol=0,atol=0)
        t=ISICTransform(True);torch.manual_seed(1);a=t(image,93)
        torch.manual_seed(200);b=t(image,93)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(torch.equal(a,t(image,94)))

    def test_fixed_six_client_holdout_and_eight_candidate_bacc(self):
        args=args_for();args.unseen=5
        tr,va,te,u=make_loaders(frame(),args)
        self.assertEqual(set(tr),set(range(5)));self.assertEqual(len(u.dataset),4)
        self.assertEqual({r for r in u.dataset.df.split},{'train','validation','test'})
        logits=torch.full((4,8),-9.);logits[range(4),[0,1,7,2]]=5
        labels=torch.tensor([0,0,2,2])
        result=evaluate(nn.Identity(),DataLoader(TensorDataset(logits,labels),batch_size=3),'cpu')
        self.assertEqual(result['bacc'],.5)
        self.assertEqual(result['support'],[2,0,2,0,0,0,0,0])
        self.assertIsNone(result['per_class_recall'][7])


class UnifiedFederationTests(unittest.TestCase):
    def test_sample_weighted_federation_private_B_and_persistent_cosine_adamw(self):
        loader={c:DataLoader(TensorDataset(torch.randn(n,3,8,8),torch.full((n,),c)),batch_size=2,
                            generator=torch.Generator()) for c,n in [(0,4),(1,2)]}
        for alg in METHODS:
            args=args_for(alg);model=tiny_model(args)
            method=UnifiedFederatedCLIP(args,{0:4,1:2},model,{'fixture':True})
            for r in range(2):
                updated={}
                for c in loader:
                    method.client_train(c,loader[c],r);updated[c]=method.trainable_state()
                method.aggregate()
                for n,t in method.shared.items():
                    torch.testing.assert_close(t,updated[0][n]*(2/3)+updated[1][n]/3)
                if alg=='fedsalora':
                    saved=copy.deepcopy(method.private);method.global_model()
                    for n in method.private_names:torch.testing.assert_close(method.parameters[n],(saved[0][n]+saved[1][n])/2)
                    assert_state(self,method.private,saved)
                    for c in loader:
                        method.personal_model(c)
                        for n in method.private_names:torch.testing.assert_close(method.parameters[n],saved[c][n])
                self.assertEqual(method.steps,{0:(r+1)*2,1:r+1})
            for c,opt in method.optimizer_states.items():
                self.assertTrue(all(int(s['step'])==method.steps[c] for s in opt['state'].values()))
                self.assertEqual(opt['param_groups'][0]['lr'],method.learning_rate(c))
            restored=UnifiedFederatedCLIP(args,{0:4,1:2},tiny_model(args),{'fixture':True})
            restored.load_state_dict(copy.deepcopy(method.state_dict()));assert_state(self,restored.state_dict(),method.state_dict())

    def test_crash_resume_matches_uninterrupted_training_and_selection(self):
        data=frame();meta={'assignments_sha256':'fixture'}
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('biomedclip','openai_clip'):
                for alg in METHODS:
                    with self.subTest(backbone=name,method=alg):
                        args=args_for(alg,name);args.unseen=5;args.output=Path(tmp)/name/alg/'full'
                        full=main_clip.run_experiment(args,data,meta,{'fixture':name},tiny_model)
                        args.output=Path(tmp)/name/alg/'interrupted'
                        original=UnifiedFederatedCLIP.client_train
                        def interrupt(self,c,loader,r):
                            if r==1:raise RuntimeError('planned interruption')
                            return original(self,c,loader,r)
                        with patch.object(UnifiedFederatedCLIP,'client_train',interrupt),self.assertRaisesRegex(RuntimeError,'planned'):
                            main_clip.run_experiment(args,data,meta,{'fixture':name},tiny_model)
                        args.resume=True
                        restored=main_clip.run_experiment(args,data,meta,{'fixture':name},tiny_model)
                        for k in ('G','P','U','O','best_round','selection_score'):self.assertEqual(full[k],restored[k])
                        a=torch.load(full['best_checkpoint'],weights_only=False)
                        b=torch.load(restored['best_checkpoint'],weights_only=False)
                        assert_state(self,a['method'],b['method'])
                        if alg!='fedsalora':self.assertEqual(restored['G'],restored['P'])
                        with patch('main_clip.evaluate_selected',side_effect=AssertionError('Final test repeated')):
                            self.assertEqual(main_clip.run_experiment(args,data,meta,{'fixture':name},tiny_model),json.loads(json.dumps(restored)))

    def test_search_uses_validation_objective_and_tests_only_the_winner(self):
        data=frame();finished=[];tests=[]
        def score(method,loaders):
            lr=method.args.lr
            if math.isclose(lr,6e-5):g,p=.9,.2
            elif math.isclose(lr,2e-4):g,p=.4,.8
            else:g,p=.5,.7
            if method.completed_rounds==1:finished.append(lr)
            return {'G_val':g,'P_val':p,'details':{}}
        def final_test(method,*loaders):
            self.assertEqual(len(finished),3);tests.append(method.args.lr)
            return {'G':.3,'P':.8,'U':.5,'O':1.6/3,'details':{}}
        with tempfile.TemporaryDirectory() as tmp:
            args=args_for('fedsalora','openai_clip','--rounds','1','--search');args.output=Path(tmp);args.unseen=5
            with patch('main_clip.validate',score),patch('main_clip.test_capabilities',final_test):
                result=main_clip.run_experiment(args,data,{'assignments_sha256':'fixture'},{'fixture':True},tiny_model)
            self.assertEqual(result['search']['selected_multiplier'],1.)
            self.assertEqual(tests,[2e-4]);self.assertEqual(result['search']['test_evaluations'],1)
            self.assertEqual(result['search']['total_training_rounds'],3)
            self.assertTrue(Path(result['best_checkpoint']).exists())
            self.assertFalse(list((Path(tmp)/'trials/lr_0.3').rglob('*.pth')))
            args.resume=True
            with patch('main_clip.evaluate_selected',side_effect=AssertionError('Final test repeated')):
                self.assertEqual(main_clip.run_experiment(args,data,{'assignments_sha256':'fixture'},{'fixture':True},tiny_model),json.loads(json.dumps(result)))
            with patch('main_clip.source_identity',return_value={'sha256':'changed-code'}):
                with self.assertRaisesRegex(ValueError,'Search configuration changed'):
                    main_clip.run_experiment(args,data,{'assignments_sha256':'fixture'},{'fixture':True},tiny_model)

    def test_small_strict_improvements_saved_separately_from_patience(self):
        def score(method,loaders):
            value={1:.5,2:.5004,3:.5008}.get(method.completed_rounds,.4)
            return {'G_val':value,'P_val':value,'details':{}}
        with tempfile.TemporaryDirectory() as tmp:
            args=args_for('fedavglora','openai_clip','--rounds','10','--min_train_rounds','5','--patience','3')
            args.output=Path(tmp);args.unseen=5
            with patch('main_clip.validate',score):
                result=main_clip.run_trial(args,frame(),{'assignments_sha256':'fixture'},{'fixture':True},tiny_model)
            self.assertEqual((result['best_round'],result['stopped_round']),(3,5))
            self.assertEqual(result['selection_score'],.5008)
            self.assertLessEqual(len(list((Path(tmp)/'checkpoints').glob('*.pth'))),2)


if __name__=='__main__':unittest.main()
