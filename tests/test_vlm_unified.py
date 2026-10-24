"""Protocol invariants on real tensors; native model integration is a separate process."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from main_vlm import parse_args, run
from alg.VLM.unified import FederatedVLM
from network.VLM.unified_lora import UnifiedLoRALinear, inject
from network.VLM.unified import centered_square, UnifiedLLaVA
from util.vlm.protocol import cpu_copy, configure_precision, schedule_scale
from util.vlm.metrics import macro


class TinyVLM(nn.Module):
    def __init__(self,args):
        super().__init__(); self.args=args
        self.lora_A=nn.Parameter(torch.tensor([[.1,.2],[-.3,.4]]))
        self.lora_B=nn.Parameter(torch.zeros(2,2))
        self.mm_projector=nn.Linear(2,2)
        self.reference_parameters=sum(p.numel() for p in self.parameters());self.layout=[]
    @property
    def device(self):return self.lora_A.device
    def train_mode(self): self.eval()
    def loss_sum(self,rows):
        x=torch.tensor([r['features'] for r in rows])
        with torch.autocast('cpu',dtype=torch.bfloat16):
            logits=self.mm_projector(x)+x@self.lora_A.T@self.lora_B.T
        losses=[F.cross_entropy(logits[i:i+1].float(),torch.tensor([r['label']]),reduction='sum')*r['tokens']
                for i,r in enumerate(rows)]
        return sum(losses),sum(r['tokens'] for r in rows),[{'visual_tokens':576} for _ in rows]
    def regularizer_backward(self,*args):return 0.
    def generate_one(self,row):
        return {'raw_output':str(row['answer']),'prompt':row['question'], 'generated_token_ids':[3,2],
                'generated_token_count':2,'stop_reason':'eos','reached_length_limit':False}


def args_for(tmp_path,method='fedavglora_vlm',**changes):
    args=parse_args(['--alg',method,'--device','cpu','--rounds','4','--smoke_samples','5',
                     '--output',str(tmp_path),'--micro_batch','2','--accumulation','2'])
    for k,v in changes.items(): setattr(args,k,v)
    return args


def samples(n=5):
    return [dict(id=str(i),features=[.1+i*.2,-.2+i*.1],label=i%2,tokens=i+1,
                 image='image.png',answer='Yes',question='Visible?',answer_type='CLOSED',dataset='toy') for i in range(n)]


def make_method(args,counts):
    configure_precision(args.seed)
    return FederatedVLM(args,TinyVLM(args),counts)


@pytest.mark.parametrize('method',['fedavglora_vlm','fedsalora_vlm','fedpego_vlm'])
def test_224_targets_gqa_rank_and_aligned_initialization(method):
    def backbone():
        layers=[]
        for _ in range(32):
            layer=nn.Module(); layer.self_attn=nn.Module();layer.mlp=nn.Module()
            for n,out in [('q_proj',8),('k_proj',2),('v_proj',2),('o_proj',8)]:
                setattr(layer.self_attn,n,nn.Linear(8,out,bias=False))
            for n,a,b in [('gate_proj',8,28),('up_proj',8,28),('down_proj',28,8)]:
                setattr(layer.mlp,n,nn.Linear(a,b,bias=False))
            layers.append(layer)
        return SimpleNamespace(layers=layers)
    a,b=backbone(),backbone()
    first=inject(a,'fedavglora_vlm',9);second=inject(b,method,9)
    assert len(first)==len(second)==224
    for x,y in zip(a.layers,b.layers):
        for parent,names in [('self_attn',['q_proj','k_proj','v_proj','o_proj']),('mlp',['gate_proj','up_proj','down_proj'])]:
            for name in names:
                base,target=getattr(getattr(x,parent),name),getattr(getattr(y,parent),name)
                assert torch.equal(base.groups[0].lora_A,torch.cat([g.lora_A for g in target.groups]))
                assert all(not torch.count_nonzero(g.lora_B) for g in target.groups)
                assert sum(g.lora_A.shape[0] for g in target.groups)==16
    assert b.layers[0].self_attn.k_proj.groups[0].lora_B.shape[0]==2


def test_pego_sum_and_regularizer_gradients():
    layer=UnifiedLoRALinear(nn.Linear(5,7,bias=False),4,torch.Generator().manual_seed(4))
    with torch.no_grad():
        for g in layer.groups:g.lora_B.normal_(std=.1)
    x=torch.randn(3,5);delta=sum(g.lora_B@g.lora_A for g in layer.groups)
    torch.testing.assert_close(layer(x),F.linear(x,layer.linear.weight+delta))
    preserve,diversify=layer.penalties(2)
    changes=[g.lora_B@g.lora_A for g in layer.groups]
    expected=sum((layer.linear.weight@d.T).abs().sum() for d in changes)
    expected+=sum((changes[i]@changes[j].T).abs().sum() for i in range(4) for j in range(i+1,4))
    torch.testing.assert_close(preserve+diversify,expected)
    parameters=[p for g in layer.groups for p in g.parameters()]
    actual=torch.autograd.grad(preserve+diversify,parameters)
    reference=torch.autograd.grad(expected,parameters)
    for x,y in zip(actual,reference):torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize('optimizer_device',['cpu','model'])
def test_token_normalization_tail_and_fp32_state(tmp_path,optimizer_device):
    args=args_for(tmp_path,optimizer_device=optimizer_device,accumulation=3)
    method=make_method(args,{0:5});reference=make_method(copy.deepcopy(args),{0:5})
    # Move past warmup's zero-lr first step to expose parameter update errors.
    method.steps[0]=reference.steps[0]=1
    rows=samples();before=cpu_copy(method.params)
    method.train_client(0,[rows[:2],rows[2:4],rows[4:]],0)
    reference.train_client(0,[rows],0)
    for name,p in method.params.items():
        torch.testing.assert_close(p,reference.params[name],atol=2e-7,rtol=2e-5)
        assert p.dtype==torch.float32
    assert any(not torch.equal(before[n],p) for n,p in method.params.items())
    assert method.tokens[0]==15 and method.steps[0]==2
    assert all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32
               for v in method.optimizers[0]['state'].values())


@pytest.mark.parametrize('method',['fedavg_vlm','fedavglora_vlm','fedsalora_vlm','fedpego_vlm'])
def test_weighted_broadcast_private_B_and_resume(tmp_path,method):
    args=args_for(tmp_path,method,optimizer_device='cpu',micro_batch=1,accumulation=1)
    state=make_method(args,{0:2,1:3});snapshot={}
    for c,n in state.counts.items():
        state.train_client(c,[[row] for row in samples(n)],0)
        snapshot[c]=cpu_copy(state.params)
        with torch.no_grad():
            # Exercise nonuniform actual updates independent of warmup's first zero step.
            state.params['lora_B'].fill_(c+2)
        if method=='fedsalora_vlm':state.private[c]['lora_B']=cpu_copy(state.params['lora_B'])
    expected={name:sum(snapshot[c][name]*(n/5) for c,n in state.counts.items()) for name in state.shared_names}
    state.aggregate()
    for n,p in expected.items():torch.testing.assert_close(state.global_state[n],p)
    if method=='fedsalora_vlm':
        private=cpu_copy(state.private)
        assert torch.equal(state.global_model(True).lora_B,torch.full((2,2),2.5))
        assert torch.equal(state.personal_model(0).lora_B,torch.full((2,2),2.))
        for c in private:assert torch.equal(private[c]['lora_B'],state.private[c]['lora_B'])
        assert state.communication['evaluation_upload']==state.communication['evaluation_download']==32
    else:
        g=cpu_copy(dict(state.global_model().named_parameters()))
        for c in state.counts:
            for n,p in state.personal_model(c).named_parameters(): assert torch.equal(p,g[n])
    restored=make_method(copy.deepcopy(args),{0:2,1:3});restored.load_state_dict(cpu_copy(state.state_dict()))
    for current in (state,restored):
        for c,n in current.counts.items(): current.train_client(c,[[row] for row in samples(n)],1)
        current.aggregate()
    for n,p in state.global_state.items():assert torch.equal(p,restored.global_state[n])
    assert state.steps==restored.steps=={0:4,1:6}


def test_strict_best_and_delta_only_controls_stopping(tmp_path):
    from util.vlm.metrics import evaluate_visible
    Image.new('RGB',(8,6)).save(tmp_path/'image.png')
    args=args_for(tmp_path/'run',data_root=tmp_path,rounds=8,min_train_rounds=3,patience=2)
    splits={0:{s:samples(2) for s in ('train','validation','test')}}
    def scores(method,sources,args,split,round_idx,*remaining):
        metrics=evaluate_visible(method,sources,args,split,round_idx,*remaining)
        if split=='validation':
            for cap in ('G','P'):metrics[cap]['All']['accuracy']=[.2,.2005,.2005][round_idx-1]
        return metrics
    with patch('main_vlm.evaluate_visible',side_effect=scores):
        result=run(args,(splits,samples(2),{}),{'tiny':True},TinyVLM)
    assert result['best_round']==2 and result['stopped_round']==3
    state=torch.load(args.output/'last.pth',weights_only=False)
    assert state['selection']['best']==.2005 and state['selection']['stop_ref']==.2
    assert state['selection']['bad']==2


def test_search_selection_does_not_use_test_scores():
    from util.vlm.queue import select_trial
    trials=[{'training':{'best_validation':.3},'U':.99},
            {'training':{'best_validation':.4},'U':.1},
            {'training':{'best_validation':.4},'U':.9}]
    assert select_trial(trials)==1


def test_four_fold_summary_uses_only_selected_candidates(tmp_path):
    from tools.vlm.summarize_vlm_unified import summarize
    for fold in range(4):
        directory=tmp_path/'llava_med'/'fedavglora_vlm'/f'unseen{fold}_seed0'
        selected=directory/'lr1';selected.mkdir(parents=True)
        score=(fold+1)/10
        metric={k:{'accuracy':score,'count':fold+2} for k in ('All','Open','Closed')}
        metrics={k:metric for k in ('G','P','U','O')}
        result={'protocol':{'backbone':'llava_med','method':'fedavglora_vlm'},'seed':0,
                'selection_metric':'balanced_val','fold':fold,'smoke_samples':0,
                'G':score,'P':score,'U':score,'O':score,'best_round':fold+1,'stopped_round':50,
                'metrics':metrics,'efficiency_at_best':{'params':'1.0M(1.00%)','communication_bytes':100},
                'efficiency_at_stop':{'communication_bytes':200,'final_evaluation_bytes':0,'peak_cuda_bytes':10}}
        (selected/'result.json').write_text(json.dumps(result))
        alternative=directory/'lr3';alternative.mkdir()
        (alternative/'result.json').write_text(json.dumps({**result,'G':99.}))
        (directory/'selection.json').write_text(json.dumps({'selected_trial':str(selected),
            'selected_lr_multiplier':1.,'search_communication_bytes':600,'search_rounds':150,
            'search_additional_validation_QA':30*(fold+1),'search_additional_validation_seconds':.5*(fold+1)}))
    rows=summarize(tmp_path)
    assert len(rows)==1 and rows[0]['complete_4_fold_result']
    assert rows[0]['G_mean']==.25 and rows[0]['best_round_mean']==2.5
    assert rows[0]['search_total_bytes']==2400 and rows[0]['search_total_rounds']==600
    assert rows[0]['search_additional_validation_QA']==300 and rows[0]['search_additional_validation_seconds']==5.
    assert rows[0]['U_All_samples']==14
    last=tmp_path/'llava_med/fedavglora_vlm/unseen3_seed0/lr1/result.json'
    last.write_text(json.dumps({**result,'smoke_samples':1}))
    row=summarize(tmp_path)[0]
    assert not row['complete_4_fold_result'] and row['completed_folds']==3


def test_fold_comparison_preserves_frozen_prompt_projector_and_lr_search():
    from tools.vlm.summarize_vlm_unified import fold_contract
    identities=[]
    for factor in (.3,1.,3.):
        result={'protocol':{'method':'promptfl_vlm','optimizer':{
            'lr':factor*1e-3,'prompt_lr':factor*1e-3,'projector_lr':None}}}
        identities.append(fold_contract(result,{'selected_lr_multiplier':factor}))
    assert identities[0]==identities[1]==identities[2]
    assert identities[0]['protocol']['optimizer']['projector_lr'] is None


def test_end_to_end_resume_json_identity_and_prediction_metadata(tmp_path):
    Image.new('RGB',(8,6)).save(tmp_path/'image.png')
    args=args_for(tmp_path/'run',data_root=tmp_path,rounds=3)
    splits={0:{s:samples() for s in ('train','validation','test')},1:{s:samples() for s in ('train','validation','test')}}
    data=(splits,samples(3),{'actual_train_counts':{0:5,1:5}})
    assert run(args,data,{'tiny':True},TinyVLM,stop_after=1) is None
    args.resume=True
    result=run(args,data,{'tiny':True},TinyVLM)
    assert result['best_round']==1 and result['stopped_round']==3
    assert result['G']==result['P']==result['U']==result['O']==1.
    rows=[json.loads(x) for x in (args.output/'predictions/best/U.jsonl').read_text().splitlines()]
    assert len(rows)==3 and rows[0]['capability']=='U'
    assert rows[0]['normalized_prediction']=='yes' and rows[0]['generated_token_count']==2
    assert rows[0]['checkpoint']=='best.pth'
    uninterrupted=args_for(tmp_path/'other',data_root=tmp_path,rounds=3)
    run(uninterrupted,data,{'tiny':True},TinyVLM)
    resumed=torch.load(args.output/'last.pth',weights_only=False)['method']
    direct=torch.load(uninterrupted.output/'last.pth',weights_only=False)['method']
    for name,value in resumed['global'].items():assert torch.equal(value,direct['global'][name])


def test_deferred_test_and_missing_category_macro(tmp_path):
    Image.new('RGB',(8,6)).save(tmp_path/'image.png')
    args=args_for(tmp_path/'run',data_root=tmp_path,rounds=1,defer_test=True)
    splits={0:{s:samples(2) for s in ('train','validation','test')}}
    result=run(args,(splits,samples(2),{}),{'tiny':True},TinyVLM)
    assert result['best_validation']==1. and not (args.output/'result.json').exists()
    assert not (args.output/'predictions/best').exists()
    value={'All':{'accuracy':.5,'count':2},'Open':{'accuracy':None,'count':0},'Closed':{'accuracy':.5,'count':2}}
    assert macro([value])['Open']['accuracy'] is None


def test_deterministic_med_padding_and_schedule():
    image=Image.new('RGB',(9,4),'white')
    assert centered_square(image,[.48,.45,.4]).tobytes()==centered_square(image,[.48,.45,.4]).tobytes()
    assert schedule_scale(0,200)==0 and schedule_scale(6,200)==1
    assert schedule_scale(200,200)==0


def test_fp32_master_retains_updates_smaller_than_bf16_resolution(tmp_path):
    args=args_for(tmp_path,lr=1e-6,projector_lr=1e-6)
    method=make_method(args,{0:2});method.steps[0]=1
    method.global_state['mm_projector.weight'].fill_(1.)
    method.train_client(0,[samples(2)],0)
    weight=method.params['mm_projector.weight'].detach()
    assert not torch.equal(weight,torch.ones_like(weight))
    assert torch.equal(weight.bfloat16(),torch.ones_like(weight,dtype=torch.bfloat16))


@pytest.mark.parametrize('eos_step',[1,64,None])
def test_greedy_eos_and_exact_new_token_limit(eos_step):
    class Decoder(nn.Module):
        def __init__(self):super().__init__();self.anchor=nn.Parameter(torch.zeros(()));self.calls=0
        def forward(self,**kwargs):
            self.calls+=1;logits=torch.zeros(1,1,4)
            logits[0,0,2 if self.calls==eos_step else 1]=1.
            return SimpleNamespace(logits=logits,past_key_values=None)
    wrapper=UnifiedLLaVA.__new__(UnifiedLLaVA);nn.Module.__init__(wrapper)
    wrapper.hf_model=Decoder()
    wrapper.tokenizer=SimpleNamespace(eos_token_id=2,decode=lambda ids,**kwargs:' Raw output ')
    wrapper.prepare=lambda rows,training:(torch.zeros(1,7,4),torch.ones(1,7,dtype=torch.bool),
        torch.arange(7).unsqueeze(0),None,[{'prompt':'question','visual_tokens':4,'expanded_tokens':7,'prompt_tokens':7}])
    out=wrapper.generate_one({'id':'one'})
    assert out['generated_token_count']==(eos_step or 64)
    assert out['stop_reason']==('eos' if eos_step else 'length')
    assert out['reached_length_limit']==(eos_step!=1)
    assert out['raw_output']==' Raw output '
