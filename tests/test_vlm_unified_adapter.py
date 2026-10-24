"""Bottleneck source equivalence, strict scope, federation and dropout resume."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Union
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from main_vlm import parse_args, run
from alg.VLM.unified_adapter import FedAvgAdapter
from network.VLM.unified_adapter import BottleneckAdapter, AdapterAfterLinear, apply_adapter_scope, AdapterLLaVA
from util.vlm.adapter_protocol import WIDTH, DROPOUT, REFERENCE, contract
from util.vlm.protocol import ROOT, cpu_copy, configure_precision, rng_state, restore_rng


def args_for(path, **overrides):
    args = parse_args(['--alg','fedavgadapter_vlm','--device','cpu','--output',str(path),'--smoke_samples','5',
                       '--rounds','4','--micro_batch','2','--accumulation','2'])
    for key,value in overrides.items():setattr(args,key,value)
    return args


def reference_linear():
    path=ROOT/'archive/reference/VLM/code/Adapter/LLM-Adapters'/REFERENCE['source_file']
    if not path.exists():pytest.skip('The user-specified LLM-Adapters reference checkout is required')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==REFERENCE['source_sha256']
    tree=ast.parse(path.read_text())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('AdapterLayer','Linear')]
    namespace={'torch':torch,'nn':nn,'F':F,'math':math,'Union':Union,'ACT2FN':{'tanh':torch.tanh}}
    # Execute the inspected pure Torch classes only, without importing old PEFT,
    # bitsandbytes, external models, training scripts or their side effects.
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['Linear']


@pytest.mark.parametrize('amp',[False,True])
@pytest.mark.parametrize('training',[False,True])
def test_matches_upstream_output_adapter_values_and_gradients(amp,training):
    torch.manual_seed(2)
    base=nn.Linear(12,8,bias=False)
    actual=AdapterAfterLinear(copy.deepcopy(base),torch.Generator().manual_seed(7))
    reference=reference_linear()(8,8,adapter_type='output_adapter',bottleneck_size=256,
        non_linearity='tanh',adapter_dropout=.05,scaling=1.,init_weights='bert',bias=False)
    reference.weight=nn.Parameter(base.weight.detach().clone(),requires_grad=False)
    with torch.no_grad():
        reference.adapter_down.weight.copy_(actual.adapter.adapter_down.weight)
        reference.adapter_up.weight.copy_(actual.adapter.adapter_up.weight)
    actual.train(training);reference.train(training)
    first=torch.randn(2,3,12,requires_grad=True);second=first.detach().clone().requires_grad_()
    torch.manual_seed(17)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):left=actual(first)
    torch.manual_seed(17)
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=amp):right=reference(second)
    torch.testing.assert_close(left,right,rtol=0,atol=0)
    left.float().square().sum().backward();right.float().square().sum().backward()
    torch.testing.assert_close(first.grad,second.grad,rtol=0,atol=0)
    for name in ('adapter_down','adapter_up'):
        torch.testing.assert_close(getattr(actual.adapter,name).weight.grad,getattr(reference,name).weight.grad,rtol=0,atol=0)
    assert actual.linear.weight.grad is None and reference.weight.grad is None


def native_like(hidden=8, intermediate=12, layers=2, device='cpu'):
    model=nn.Module();model.config=SimpleNamespace(hidden_size=hidden)
    model.model=nn.Module();model.model.layers=nn.ModuleList()
    for _ in range(layers):
        layer=nn.Module();layer.self_attn=nn.Linear(hidden,hidden,bias=False,device=device)
        layer.input_layernorm=nn.LayerNorm(hidden,device=device)
        layer.mlp=nn.Module()
        layer.mlp.gate_proj=nn.Linear(hidden,intermediate,bias=False,device=device)
        layer.mlp.up_proj=nn.Linear(hidden,intermediate,bias=False,device=device)
        layer.mlp.down_proj=nn.Linear(intermediate,hidden,bias=False,device=device)
        model.model.layers.append(layer)
    model.model.mm_projector=nn.Sequential(nn.Linear(1024,hidden,device=device),nn.GELU(),nn.Linear(hidden,hidden,device=device))
    model.model.embed_tokens=nn.Embedding(12,hidden,device=device)
    model.model.norm=nn.LayerNorm(hidden,device=device)
    model.lm_head=nn.Linear(hidden,12,bias=False,device=device)
    model.vision_tower=nn.Linear(4,4,device=device)
    model.model.image_newline=nn.Parameter(torch.zeros(hidden,device=device))
    return model


def test_scope_projector_preservation_and_32_real_dimension_counts():
    model=native_like()
    original=list(model.parameters());projector=cpu_copy(model.model.mm_projector.state_dict())
    before=sum(p.numel() for p in original)
    reference,layout=apply_adapter_scope(model,'fedavgadapter_vlm',11,expected_layers=2)
    assert before==reference and len(layout)==2
    for name,p in model.named_parameters():
        trainable='.adapter.' in name or 'mm_projector.' in name
        assert p.requires_grad==trainable
        assert p.dtype==(torch.float32 if trainable else torch.bfloat16)
    for name,p in projector.items():assert torch.equal(p,model.model.mm_projector.state_dict()[name])
    assert all(any(p is current for current in model.parameters()) for p in original)
    assert not any(isinstance(m,nn.LayerNorm) for layer in model.model.layers for m in layer.mlp.down_proj.adapter.modules())
    with pytest.raises(TypeError,match='cannot be repeated'):
        apply_adapter_scope(model,'fedavgadapter_vlm',11,expected_layers=2)
    big=native_like(4096,14336,32,'meta')
    _,layout=apply_adapter_scope(big,'fedavgadapter_vlm',11)
    adapter=sum(p.numel() for n,p in big.named_parameters() if '.adapter.' in n)
    projector=sum(p.numel() for n,p in big.named_parameters() if 'mm_projector.' in n)
    assert len(layout)==32 and adapter==67_108_864 and projector==20_979_712
    assert sum(p.numel() for p in big.parameters() if p.requires_grad)==88_088_576


def test_normal_initialization_alignment_and_rng_independence():
    torch.manual_seed(33);state=torch.get_rng_state().clone()
    first=BottleneckAdapter(128,torch.Generator().manual_seed(9))
    assert torch.equal(torch.get_rng_state(),state)
    torch.rand(173)
    second=BottleneckAdapter(128,torch.Generator().manual_seed(9))
    assert first.dropout.p==DROPOUT and WIDTH==256
    for a,b in zip(first.parameters(),second.parameters()):
        assert torch.equal(a,b) and a.dtype==torch.float32
        assert torch.count_nonzero(a)==a.numel()
        assert abs(float(a.mean()))<.0005 and abs(float(a.std())-.02)<.0005
    assert first.adapter_up.weight.data_ptr()!=second.adapter_up.weight.data_ptr()
    assert all('bias' not in name for name,p in first.named_parameters())


def records(n=5):
    return [dict(id=str(i),image='image.png',question='Is it normal?',answer='yes',answer_type='CLOSED',
                 dataset='toy',features=[.1+i*.1,.2,-.3,.5-i*.1],label=i%2,tokens=[1,17,2,29,3][i]) for i in range(n)]


class TinyAdapter(nn.Module):
    layout_kind='adapter_targets'
    def __init__(self,args):
        super().__init__();self.args=args
        self.mm_projector=nn.Sequential(nn.Linear(4,8),nn.GELU(),nn.Linear(8,8))
        self.decoder=nn.Module();self.decoder.down_proj=nn.Linear(8,8,bias=False).requires_grad_(False)
        self.head=nn.Linear(8,2).requires_grad_(False)
        self.reference_parameters=sum(p.numel() for p in self.parameters())
        self.decoder.down_proj=AdapterAfterLinear(self.decoder.down_proj,torch.Generator().manual_seed(3))
        self.layout=[{'target':'decoder.down_proj','bottleneck_size':256}]
    @property
    def device(self):return self.mm_projector[0].weight.device
    def train_mode(self):
        self.eval();self.decoder.down_proj.adapter.train()
    def regularizer_backward(self,*args):return 0.
    def loss_sum(self,rows):
        x=torch.tensor([r['features'] for r in rows]);y=torch.tensor([r['label'] for r in rows])
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=getattr(self.args,'toy_amp',True)):
            feature=self.mm_projector(x);logits=self.head(feature+self.decoder.down_proj(feature))
        counts=torch.tensor([r['tokens'] for r in rows],dtype=torch.float32)
        task=(F.cross_entropy(logits.float(),y,reduction='none')*counts).sum()
        return task,int(counts.sum()),[{'visual_tokens':576} for _ in rows]
    def generate_one(self,row):
        self.eval()
        return dict(raw_output='yes',prompt=row['question'],generated_token_ids=[3,2],generated_token_count=2,
                    stop_reason='eos',reached_length_limit=False)


def method_for(args,counts):
    configure_precision(args.seed)
    return FedAvgAdapter(args,TinyAdapter(args),counts)


@pytest.mark.parametrize('optimizer_device',['model','cpu'])
def test_weighted_fedavg_optimizer_lifecycle_and_no_frozen_updates(tmp_path,optimizer_device):
    args=args_for(tmp_path,optimizer_device=optimizer_device,micro_batch=1,accumulation=1)
    engine=method_for(args,{0:2,1:3})
    frozen={n:cpu_copy(p) for n,p in engine.model.named_parameters() if not p.requires_grad}
    assert sorted(g['reference_lr'] for g in engine.optimizer.param_groups)==[2e-5,5e-5]
    for round_idx in range(2):
        states={}
        for client,count in engine.counts.items():
            engine.train_client(client,[[r] for r in records(count)],round_idx)
            states[client]=cpu_copy(engine.params)
        expected={n:.4*states[0][n]+.6*states[1][n] for n in engine.params}
        engine.aggregate()
        for name,p in expected.items():torch.testing.assert_close(engine.global_state[name],p)
        shared=cpu_copy(dict(engine.global_model().named_parameters()))
        for client in engine.counts:
            for name,p in engine.personal_model(client).named_parameters():assert torch.equal(p,shared[name])
        for n,p in engine.model.named_parameters():
            if n in frozen:assert p.grad is None and torch.equal(p,frozen[n])
    assert engine.private_names==set() and engine.steps=={0:4,1:6}
    for client,state in engine.optimizers.items():
        for value in state['state'].values():
            assert value['exp_avg'].dtype==value['exp_avg_sq'].dtype==torch.float32
            assert int(value['step'])==engine.steps[client]
    payload=sum(p.numel()*4 for p in engine.params.values())
    assert engine.communication==dict(upload=4*payload,download=4*payload,evaluation_upload=0,evaluation_download=0)
    assert engine.efficiency()['private_parameters_per_client']==0


def test_answer_token_weighting_and_partial_accumulation_window(tmp_path):
    args=args_for(tmp_path,accumulation=4,toy_amp=False)
    first=method_for(args,{0:5});second=method_for(copy.deepcopy(args),{0:5})
    first.steps[0]=second.steps[0]=1  # past zero-LR warmup step
    # Disable stochastic dropout to isolate the token normalization invariant.
    first.model.train_mode=first.model.eval;second.model.train_mode=second.model.eval
    rows=records()
    first.train_client(0,[rows[:2],rows[2:4],rows[4:]],0)
    second.train_client(0,[rows],0)
    assert first.tokens[0]==second.tokens[0]==52
    assert first.steps[0]==second.steps[0]==2
    for name,p in first.params.items():torch.testing.assert_close(p,second.params[name],atol=1e-7,rtol=1e-5)


def test_dropout_resume_preserves_global_weights_and_client_adam(tmp_path):
    Image.new('RGB',(7,5),'white').save(tmp_path/'image.png')
    data=({0:{s:records() for s in ('train','validation','test')},
           1:{s:records(3) for s in ('train','validation','test')}},records(2),{'counts':{0:5,1:3}})
    resumed=args_for(tmp_path/'resumed',data_root=tmp_path)
    assert run(resumed,data,{'synthetic':True},TinyAdapter,stop_after=2) is None
    torch.rand(300)
    resumed.resume=True;result=run(resumed,data,{'synthetic':True},TinyAdapter)
    direct=args_for(tmp_path/'direct',data_root=tmp_path)
    run(direct,data,{'synthetic':True},TinyAdapter)
    state=torch.load(resumed.output/'last.pth',weights_only=False)['method']
    other=torch.load(direct.output/'last.pth',weights_only=False)['method']
    for name,p in state['global'].items():assert torch.equal(p,other['global'][name])
    for client,opt in state['optimizers'].items():
        for index,moment in opt['state'].items():
            for key,value in moment.items():assert torch.equal(value,other['optimizers'][client]['state'][index][key])
    assert result['G']==result['P'] and result['best_round']==1 and result['stopped_round']==4
    structure=json.loads((resumed.output/'model_structure.json').read_text())
    assert 'adapter_targets' in structure and 'lora_targets' not in structure
    prediction=json.loads((resumed.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert prediction['method']=='fedavgadapter_vlm' and prediction['checkpoint']=='best.pth'
    assert prediction['normalized_prediction']=='yes' and prediction['generated_token_ids']==[3,2]


def test_queue_lr_defaults_and_validation_policy(tmp_path):
    from util.vlm.queue import parse_adapter_queue as parse_queue
    from util.vlm.queue import jobs
    args=parse_args(['--alg','fedavgadapter_vlm']);value=contract(args)
    assert args.lr==5e-5 and args.projector_lr==2e-5 and args.micro_batch*args.accumulation==128
    assert value['selection_metric']=='G_val' and value['lora'] is None
    assert value['adapter']['bottleneck_size']==256 and value['adapter']['count']==32
    plans=list(jobs(parse_queue(['--root',str(tmp_path)])))
    assert len(plans)==24 and sum(len(trials) for _,trials in plans)==72
    for _,trials in plans:
        for trial in trials:
            parsed=parse_args(trial['options'])
            assert parsed.lr==trial['lr_multiplier']*5e-5
            assert parsed.projector_lr==trial['lr_multiplier']*2e-5
    with pytest.raises(ValueError,match='objective selection'):
        parse_args(['--selection_policy','balanced'])
