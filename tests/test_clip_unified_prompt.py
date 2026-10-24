"""Native prompt injection, private/global boundaries, routing and resume."""
import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from open_clip.model import CLIP
from timm.models.vision_transformer import VisionTransformer
from transformers import BertConfig, BertModel

import main_clip
from alg.CLIP.unified import UnifiedFederatedCLIP
from network.CLIP.unified_prompt import UnifiedPromptCLIP
from tests.test_clip_unified import assert_state, frame
from tools.clip.run_clip_unified import make_plan
from util.clip.protocol import CLASS_NAMES, PROMPT_METHODS


class Tokenizer:
    def __init__(self, length):
        self.length = length

    def __call__(self, texts):
        result = torch.zeros(len(texts), self.length, dtype=torch.long)
        for i, text in enumerate(texts):
            if text == 'X':
                content = [32]
            else:
                label = next(j for j, name in enumerate(CLASS_NAMES) if name in text)
                content = ([20, 21] if text.startswith('This') else []) + [label+10, 30]
            ids = [1, *content, 63]
            result[i, :len(ids)] = torch.tensor(ids)
        return result


class TinyOpenAI(CLIP):
    def __init__(self):
        super().__init__(embed_dim=8,
            vision_cfg={'layers':1, 'width':16, 'head_width':8, 'image_size':8, 'patch_size':4},
            text_cfg={'context_length':77, 'vocab_size':64, 'width':16, 'heads':2, 'layers':1},
            quick_gelu=True)

    def encode_image(self, image, normalize=False):
        return super().encode_image(F.interpolate(image, (8,8)), normalize)


class TinyBiomed(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.trunk = VisionTransformer(img_size=8, patch_size=4, embed_dim=16, depth=1,
                                             num_heads=2, num_classes=0, global_pool='token')
        self.visual.head = nn.Linear(16,8,bias=False)
        self.text = nn.Module()
        self.text.config = BertConfig(vocab_size=64,hidden_size=16,num_hidden_layers=1,
            num_attention_heads=2,intermediate_size=32,max_position_embeddings=256,
            hidden_dropout_prob=.2,attention_probs_dropout_prob=.2,pad_token_id=0)
        self.text.transformer = BertModel(self.text.config,add_pooling_layer=False)
        self.text.proj = nn.Linear(16,8,bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.))

    def encode_image(self, image, normalize=False):
        x = self.visual.head(self.visual.trunk(F.interpolate(image,(8,8))))
        return F.normalize(x,dim=-1) if normalize else x

    def encode_text(self, tokens, normalize=False):
        out = self.text.transformer(input_ids=tokens,attention_mask=(tokens!=0).long())
        x = self.text.proj(out.last_hidden_state[:,0])
        return F.normalize(x,dim=-1) if normalize else x


def args_for(method='promptfl', backbone='biomedclip', *extra):
    return main_clip.parse_args(['--alg',method,'--backbone',backbone,'--device','cpu','--num_workers','0',
        '--batch','2','--eval_batch','2','--rounds','3','--checkpoint_every','1',
        '--patience','0','--min_train_rounds','0','--trip_cluster_iters','4',*extra])


def model_for(args):
    torch.manual_seed(args.seed)
    native = TinyBiomed() if args.backbone=='biomedclip' else TinyOpenAI()
    return UnifiedPromptCLIP(native,Tokenizer(256 if args.backbone=='biomedclip' else 77),args)


class PromptNativeTests(unittest.TestCase):
    def test_injection_preserves_native_positions_masks_pooling_and_frozen_scope(self):
        for backbone in ('biomedclip','openai_clip'):
            paired = None
            for method in PROMPT_METHODS:
                args=args_for(method,backbone);model=model_for(args);model.train()
                self.assertFalse(any(m.training for m in model.backbone.modules()))
                ids=model.prompt_token_ids
                with torch.no_grad():
                    embeddings=model.word_embedding(ids)
                    expected=model.backbone.encode_text(ids,normalize=True)
                    torch.testing.assert_close(model._encode_embeddings(embeddings,ids),expected,rtol=0,atol=0)
                if method=='promptfl':paired=model.ctx.detach().clone()
                elif method=='fedpgp':torch.testing.assert_close(paired,model.sigma,rtol=0,atol=0)
                self.assertEqual({n for n,p in model.named_parameters() if p.requires_grad},
                                 {'sigma','U','V'} if method=='fedpgp' else {'ctx'})
                x=torch.randn(2,3,8,8);labels=torch.tensor([0,1])
                before={n:p.detach().clone() for n,p in model.backbone.named_parameters()}
                loss,components=model.training_objective(x,labels,args)
                self.assertTrue(torch.isfinite(loss));loss.backward()
                for n,p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad,n);self.assertTrue(torch.isfinite(p.grad).all())
                        self.assertGreater(float(p.grad.abs().sum()),0.,n)
                    else:self.assertIsNone(p.grad,n)
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0)
                opt.step()
                for n,p in model.backbone.named_parameters():torch.testing.assert_close(p,before[n],rtol=0,atol=0)
                self.assertFalse(model.reference_features.requires_grad)
                self.assertFalse(model.word_embedding._forward_hooks)

    def test_fedpgp_objective_keeps_global_and_personal_gradients_and_fixed_reference(self):
        args=args_for('fedpgp');model=model_for(args);model.train()
        x=torch.randn(2,3,8,8);labels=torch.tensor([1,2])
        logits,aux=model(x,return_aux=True)
        shared=model.encode_context(model.sigma)
        scores=torch.stack((F.cosine_similarity(model.reference_text(),shared),
                            F.cosine_similarity(shared,aux['text_features'])),dim=1)/.5
        expected=F.cross_entropy(logits,labels)+F.cross_entropy(scores,torch.zeros(8,dtype=torch.long))
        loss,_=model.training_objective(x,labels,args)
        torch.testing.assert_close(loss,expected,rtol=0,atol=0)
        loss.backward()
        self.assertTrue(all(getattr(model,k).grad.abs().sum()>0 for k in ('sigma','U','V')))
        self.assertFalse(model.reference_text().requires_grad)

    def test_trip_routing_and_logits_are_independent_of_batch_companions(self):
        for backbone in ('biomedclip','openai_clip'):
            args=args_for('tripclip',backbone);model=model_for(args).eval()
            x=torch.randn(3,3,8,8)
            with torch.no_grad():
                batch,aux=model(x,return_aux=True)
                singles=torch.cat([model(sample[None]) for sample in x])
                reverse=model(x.flip(0)).flip(0)
            torch.testing.assert_close(batch,singles,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(batch,reverse,atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(aux['routing_weights'].sum(-1),torch.ones(3))
            self.assertTrue((aux['routing_weights']>=0).all())
            self.assertEqual(model.ctx.shape,(4,16,16))
            old=model.ctx[1:].detach().clone()
            with torch.no_grad():model.ctx[0].add_(1)
            torch.testing.assert_close(model.ctx[1:],old,rtol=0,atol=0)
            self.assertFalse(model.route_keys.requires_grad)

    def test_trip_debias_is_teacher_to_student_and_matches_soft_ce_gradient(self):
        args=args_for('tripclip');model=model_for(args);model.train()
        x=torch.randn(2,3,8,8);labels=torch.tensor([0,1])
        logits,aux=model(x,return_aux=True)
        teacher=model.backbone.logit_scale.exp()*aux['image_features']@model.reference_text().T
        expected_kl=F.kl_div(F.log_softmax(logits,-1),F.softmax(teacher,-1),reduction='batchmean')
        loss,terms=model.training_objective(x,labels,args)
        torch.testing.assert_close(terms['debias_kl'],expected_kl,rtol=1e-4,atol=1e-6)
        grad_ce=torch.autograd.grad(loss,model.ctx,retain_graph=True)[0]
        grad_kl=torch.autograd.grad(terms['classification']+terms['debias_kl'],model.ctx)[0]
        torch.testing.assert_close(grad_ce,grad_kl,rtol=0,atol=0)


class PromptFederationTests(unittest.TestCase):
    def test_shared_private_and_communication_preserve_method_rules(self):
        for name in PROMPT_METHODS:
            args=args_for(name)
            method=UnifiedFederatedCLIP(args,{0:2,1:4},model_for(args),{})
            self.assertEqual(method.weights,{0:.5,1:.5} if name=='promptfl' else {0:1/3,1:2/3})
            loaders={c:DataLoader(TensorDataset(torch.randn(n,3,8,8),torch.full((n,),c)),batch_size=2,
                                 generator=torch.Generator()) for c,n in ((0,2),(1,4))}
            for c in loaders:method.client_train(c,loaders[c],0)
            method.aggregate()
            personal=copy.deepcopy(method.private)
            global_logits=method.global_model()(torch.ones(2,3,8,8)).detach()
            if name=='fedpgp':
                with torch.no_grad():method.model.U.add_(100);method.model.V.add_(100)
                torch.testing.assert_close(method.global_model()(torch.ones(2,3,8,8)),global_logits,rtol=0,atol=0)
                assert_state(self,personal,method.private)
                method.personal_model(0)
                torch.testing.assert_close(method.model.U,personal[0]['U'],rtol=0,atol=0)
                self.assertEqual(set(method.shared),{'sigma'})
            self.assertEqual(method.payloads(evaluation=True),{0:(0,0),1:(0,0)})
            restored=UnifiedFederatedCLIP(args,{0:2,1:4},model_for(args),{})
            restored.load_state_dict(method.state_dict())
            assert_state(self,method.state_dict(),restored.state_dict())
            if name=='tripclip':
                broken=copy.deepcopy(method.state_dict());broken['auxiliary']['route_keys'][0,0]+=1
                with self.assertRaisesRegex(ValueError,'routing keys'):restored.load_state_dict(broken)

    def test_one_epoch_warmup_and_persistent_adam_follow_client_step_budget(self):
        args=args_for('promptfl');method=UnifiedFederatedCLIP(args,{0:4},model_for(args),{})
        loader=DataLoader(TensorDataset(torch.randn(4,3,8,8),torch.zeros(4,dtype=torch.long)),batch_size=2,
                          generator=torch.Generator())
        rates=[]
        for r in range(3):
            row=method.client_train(0,loader,r);rates.append((row['lr_first'],row['lr_next']))
            method.aggregate()
        self.assertEqual(rates[0],(1e-5,1e-4))
        self.assertAlmostEqual(rates[1][0],1e-4);self.assertAlmostEqual(rates[1][1],5e-5)
        self.assertAlmostEqual(rates[2][0],5e-5);self.assertEqual(rates[2][1],0.)
        self.assertEqual(method.steps[0],6)
        self.assertTrue(all(int(state['step'])==6 for state in method.optimizer_states[0]['state'].values()))

    def test_prompt_resume_matches_uninterrupted_training_on_both_backbones(self):
        data=frame();meta={'assignments_sha256':'fixture'}
        with tempfile.TemporaryDirectory() as tmp:
            for backbone in ('biomedclip','openai_clip'):
                for name in PROMPT_METHODS:
                    with self.subTest(backbone=backbone,method=name):
                        args=args_for(name,backbone);args.unseen=5;args.output=Path(tmp)/backbone/name/'full'
                        complete=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        args.output=Path(tmp)/backbone/name/'resume'
                        original=UnifiedFederatedCLIP.client_train
                        def interrupt(self,client,loader,r):
                            if r==1:raise RuntimeError('planned interruption')
                            return original(self,client,loader,r)
                        with patch.object(UnifiedFederatedCLIP,'client_train',interrupt),self.assertRaisesRegex(RuntimeError,'planned'):
                            main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        args.resume=True
                        resumed=main_clip.run_experiment(args,data,meta,{'fixture':backbone},model_for)
                        for k in ('G','P','U','O','selection_score','best_round'):
                            self.assertEqual(complete[k],resumed[k])
                        full=torch.load(complete['best_checkpoint'],weights_only=False)
                        restored=torch.load(resumed['best_checkpoint'],weights_only=False)
                        assert_state(self,full['method'],restored['method'])
                        self.assertEqual(resumed['selection_metric'],'P_val' if name=='fedpgp' else 'G_val')
                        if name!='fedpgp':self.assertEqual(resumed['G'],resumed['P'])
                        stats=resumed['efficiency_at_stop']
                        self.assertEqual(stats['ga_feedback_upload_bytes'],0)
                        self.assertTrue(all(v['bytes']==0 for v in stats['private_auxiliary_state_per_client'].values()))
                        if name=='tripclip':
                            self.assertEqual(stats['fixed_auxiliary_state']['route_keys']['elements'],4*16)
                            self.assertEqual(stats['fixed_auxiliary_tensor_bytes'],(4*16+8*8)*4)
                            self.assertEqual(stats['prompt_experts'],4)
                            self.assertEqual(stats['expert_trainable_parameters'],stats['shared_trainable_parameters'])
                            self.assertEqual(stats['expert_parameters_per_expert'],
                                             restored['method']['shared']['ctx'][0].numel())
                        else:
                            self.assertEqual(stats['expert_trainable_parameters'],0)

    def test_prompt_launch_plan_does_not_change_full_lora_group(self):
        args=SimpleNamespace(method='prompt',backbones='both',fold='all',output_root=Path('/unused'),seed=0,
                             python='python',data_root=Path('/data'),assets=Path('/weights'),single_lr=False)
        plan=make_plan(args)
        self.assertEqual(len(plan),36);self.assertEqual(sum(p['trials'] for p in plan),108)
        self.assertEqual({p['method'] for p in plan},set(PROMPT_METHODS))
        args.method='full_lora';self.assertEqual(len(make_plan(args)),48)
        args.method='lora';self.assertEqual(len(make_plan(args)),36)


if __name__=='__main__':unittest.main()
