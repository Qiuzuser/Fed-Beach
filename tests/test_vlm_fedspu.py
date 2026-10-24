"""Independent masked-Adam oracle, private history, source aggregation and resume."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import List
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import MistralConfig,MistralForCausalLM

from main_vlm import parse_args,run
from alg.VLM.fedspu import FedSPUVLM
from network.VLM.fedspu import MistralNeuronSelector,apply_fedspu_scope
from util.vlm.fedspu import RoundMaskedAdamW,gather,scatter,index_tuple
from util.vlm.selective_protocol import VERSION,REFERENCE,contract
from util.vlm.protocol import ROOT,cpu_copy,configure_precision,schedule_scale


def args_for(path,**changes):
    args=parse_args(['--alg','fedspu_vlm','--device','cpu','--rounds','3','--smoke_samples','4',
        '--micro_batch','1','--accumulation','2','--output',str(path)])
    for key,value in changes.items():setattr(args,key,value)
    return args


def records(n=4):
    return [dict(id=str(i),image='image.png',dataset='toy',question='Visible?',answer='yes',
        answer_type='CLOSED',features=[.1+i*.2,.5,-.3,.9-i*.1],label=i%4,tokens=[2,13,5,7][i]) for i in range(n)]


class TinyFedSPU(nn.Module):
    layout_kind='original_decoder_candidates'
    def __init__(self,args):
        super().__init__();self.args=args
        cfg=MistralConfig(hidden_size=8,intermediate_size=16,num_hidden_layers=2,num_attention_heads=2,
            num_key_value_heads=1,vocab_size=4,sliding_window=None,attention_dropout=0.)
        cfg.mm_hidden_size=4
        self.hf_model=MistralForCausalLM(cfg)
        self.hf_model.model.mm_projector=nn.Sequential(nn.Linear(4,8),nn.GELU(),nn.Linear(8,8))
        self.hf_model.model.vision_stub=nn.Linear(4,4)
        self.reference_parameters,self.layout=apply_fedspu_scope(self.hf_model,args.alg,args.seed,2)
        if not getattr(args,'toy_amp',True):
            for p in self.hf_model.parameters():p.data=p.data.float()
    @property
    def device(self):return next(self.parameters()).device
    def train_mode(self):self.eval()
    def loss_sum(self,rows):
        features=torch.tensor([r['features'] for r in rows])[:,None,:]
        features=features+torch.tensor([0.,.1,-.2])[None,:,None]
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=getattr(self.args,'toy_amp',True)):
            embeds=self.hf_model.model.mm_projector(features)
            logits=self.hf_model(inputs_embeds=embeds,use_cache=False).logits[:,-1]
        count=torch.tensor([r['tokens'] for r in rows],dtype=torch.float32)
        loss=(F.cross_entropy(logits.float(),torch.tensor([r['label'] for r in rows]),reduction='none')*count).sum()
        return loss,int(count.sum()),[{'visual_tokens':576} for _ in rows]
    def generate_one(self,row):
        self.eval()
        return dict(raw_output='yes',prompt=row['question'],generated_token_ids=[2],generated_token_count=1,
                    stop_reason='eos',reached_length_limit=False)


def engine(path,counts=None,**changes):
    args=args_for(path,**changes);configure_precision(args.seed)
    return FedSPUVLM(args,TinyFedSPU(args),counts or {0:2,1:4})


def dense_mask(shape,coords):
    mask=torch.zeros(shape,dtype=torch.bool)
    mask[index_tuple(coords)]=True
    return mask


def train_round(method,t):
    local={}
    for client,n in method.counts.items():
        method.train_client(client,[[r] for r in records(n)],t)
        local[client]=cpu_copy(method.params)
    return local


def test_original_scope_gqa_swiglu_norm_and_calibration():
    model=TinyFedSPU(args_for('unused'));selector=MistralNeuronSelector(model)
    coordinates=selector.coordinates(selector.sample(torch.Generator().manual_seed(2)))
    counts={n:gather(dict(model.named_parameters())[n],indices).numel() for n,indices in coordinates.items()}
    assert counts==selector.counts() and sum(counts.values())==selector.active_count
    for name,p in model.named_parameters():
        assert p.requires_grad==(name in selector.shapes or name in selector.always_names)
        assert '.adapter.' not in name and 'lora_' not in name and 'prompt' not in name
    q=coordinates[selector.prefix+'0.self_attn.q_proj.weight'][0]
    k=coordinates[selector.prefix+'0.self_attn.k_proj.weight'][0]
    assert len(q)==2*len(k)
    assert torch.equal(coordinates[selector.prefix+'0.mlp.gate_proj.weight'][0],
                       coordinates[selector.prefix+'0.mlp.up_proj.weight'][0])
    assert selector.active_count==sum(counts.values()) and 0<selector.rate<1


@pytest.mark.parametrize('optimizer_device',['model','cpu'])
def test_packed_gradient_accumulation_matches_independent_adamw_and_freezes_inactive(tmp_path,optimizer_device):
    args=args_for(tmp_path,toy_amp=False);configure_precision(13)
    model=TinyFedSPU(args);reference=copy.deepcopy(model)
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    refs={n:p for n,p in reference.named_parameters() if p.requires_grad}
    selector=MistralNeuronSelector(model);selection=selector.sample(torch.Generator().manual_seed(18))
    coordinates=selector.coordinates(selection);before=cpu_copy(params)
    worker=RoundMaskedAdamW(params,coordinates,2e-5,device='cpu')
    rows=records();total=sum(r['tokens'] for r in rows)
    try:
        for group in (rows[:1],rows[1:3],rows[3:]):model.loss_sum(group)[0].backward()
        assert all(p.grad is None for p in params.values())
        reference.loss_sum(rows)[0].backward()
        work={n:nn.Parameter(gather(p.detach(),coordinates.get(n)).clone()) for n,p in refs.items()}
        for n,p in work.items():
            expected=gather(refs[n].grad,coordinates.get(n))
            torch.testing.assert_close(worker.active[n].grad,expected,rtol=2e-5,atol=1e-6)
            p.grad=expected/total
        torch.nn.utils.clip_grad_norm_(list(work.values()),1.)
        optimizer=torch.optim.AdamW(work.values(),lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        optimizer.step();worker.step(total,2e-5)
        for name,p in refs.items():
            scatter(p,coordinates.get(name),work[name])
            torch.testing.assert_close(params[name],p,rtol=2e-5,atol=1e-7)
            if name in coordinates:
                mask=dense_mask(p.shape,coordinates[name])
                assert torch.equal(params[name][~mask],before[name][~mask])
        assert any(not torch.equal(before[n],p) for n,p in params.items() if n in selector.always_names)
        assert all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float32 for v in worker.optimizer.state.values())
    finally:worker.close()


def test_reference_matrix_aggregation_matches_coordinate_weighting():
    path=ROOT/'archive/reference/VLM/code/FedSPU/CIFAR10/util.py'
    if not path.exists():pytest.skip('Requested FedSPU reference checkout required')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==REFERENCE['source_sha256']['CIFAR10/util.py']
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='spu_aggregation']
    def aggregate(values):
        total=sum(n for _,n in values)
        return [sum(np.asarray(p[i])*n for p,n in values)/total for i in range(len(values[0][0]))]
    namespace=dict(List=List,FitRes=object,np=np,deepcopy=copy.deepcopy,parameters_to_ndarrays=lambda x:x,
                   aggregate=aggregate,NUM_CHANNELS=3,Learnable_Params=[],FILTER_PARAMS=[])
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    original=np.arange(9,dtype=np.float32).reshape(3,3)
    clients=[SimpleNamespace(parameters=[np.array([[10.,11.,12.],[20.,21.,22.]],dtype=np.float32)],num_examples=2,
                             metrics={'drop_info':{'matrix.weight':[0,1]}}),
             SimpleNamespace(parameters=[np.array([[30.,31.,32.]],dtype=np.float32)],num_examples=6,
                             metrics={'drop_info':{'matrix.weight':[1]}})]
    actual=namespace['spu_aggregation'](clients,[original])[0]
    expected=original.copy();expected[0]=[10,11,12];expected[1]=(clients[0].parameters[0][1]*2+clients[1].parameters[0][0]*6)/8
    np.testing.assert_array_equal(actual,expected)


def test_partial_aggregation_next_broadcast_optimizer_reset_and_global_routing(tmp_path):
    method=engine(tmp_path,accumulation=1)
    frozen={n:cpu_copy(p) for n,p in method.model.named_parameters() if not p.requires_grad}
    for t in range(2):
        previous=cpu_copy(method.global_state);trained_masks=cpu_copy(method.masks)
        local=train_round(method,t);expected={}
        for name in method.llm_names:
            numerator=torch.zeros_like(previous[name]);denominator=torch.zeros_like(numerator)
            for client,count in method.counts.items():
                mask=dense_mask(numerator.shape,method.selector.coordinates(trained_masks[client])[name])
                numerator[mask]+=local[client][name][mask]*count;denominator[mask]+=count
            expected[name]=previous[name].clone();covered=denominator>0
            expected[name][covered]=numerator[covered]/denominator[covered]
        for name in method.projector_names:
            expected[name]=sum(local[c][name]*n/sum(method.counts.values()) for c,n in method.counts.items())
        method.aggregate()
        for name,value in expected.items():torch.testing.assert_close(method.global_state[name],value,atol=1e-7,rtol=1e-6)
        for client in method.counts:
            coordinates=method.selector.coordinates(method.masks[client])
            method.personal_model(client)
            for name in method.llm_names:
                mask=dense_mask(previous[name].shape,coordinates[name])
                assert torch.equal(method.params[name][mask],method.global_state[name][mask])
                assert torch.equal(method.params[name][~mask],local[client][name][~mask])
            stats=method.last_components[client]
            assert stats['adam_step_max']==method.counts[client]
            assert stats['cumulative_steps']==(t+1)*method.counts[client]
            assert method.optimizer is None
        histories=cpu_copy(method.client_states);masks=cpu_copy(method.masks)
        method.global_model(count_communication=True)
        for name,p in method.params.items():assert torch.equal(p,method.global_state[name])
        for client in method.counts:
            for name,p in histories[client].items():assert torch.equal(p,method.client_states[client][name])
            assert method.selector.digest(masks[client])==method.selector.digest(method.masks[client])
    assert any(not torch.equal(method.client_states[0][n],method.client_states[1][n]) for n in method.llm_names)
    for n,p in method.model.named_parameters():
        if n in frozen:assert torch.equal(p,frozen[n]) and p.grad is None
    info=method.efficiency();payload=method.payload_bytes(method.masks[0])
    assert info['communication']['upload']==info['communication']['download']==4*payload
    assert info['communication']['evaluation_download']==4*4*(method.selector.candidate_count-method.selector.active_count)
    assert info['activity']['cumulative_global_LLM_union']>=method.selector.active_count


def test_end_to_end_resume_restores_private_histories_masks_schedule_and_selection(tmp_path):
    Image.new('RGB',(7,5)).save(tmp_path/'image.png')
    data=({0:{s:records(2) for s in ('train','validation','test')},1:{s:records(4) for s in ('train','validation','test')}},records(1),{})
    resumed=args_for(tmp_path/'resumed',data_root=tmp_path)
    assert run(resumed,data,{'synthetic':True},TinyFedSPU,stop_after=1) is None
    resumed.resume=True;result=run(resumed,data,{'synthetic':True},TinyFedSPU)
    direct=args_for(tmp_path/'direct',data_root=tmp_path)
    run(direct,data,{'synthetic':True},TinyFedSPU)
    first=torch.load(resumed.output/'last.pth',weights_only=False)['method']
    other=torch.load(direct.output/'last.pth',weights_only=False)['method']
    for name,value in first['global'].items():assert torch.equal(value,other['global'][name])
    for c in first['clients']:
        for name,value in first['clients'][c].items():assert torch.equal(value,other['clients'][c][name])
        assert torch.equal(first['mask_rng'][c],other['mask_rng'][c])
    assert first['optimizer_states']=={} and first['steps']==other['steps']
    assert result['selection_metric']=='P_val' and result['best_round']==1 and result['stopped_round']==3
    record=json.loads((resumed.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert record['method']=='fedspu_vlm' and record['checkpoint']=='best.pth'


@pytest.mark.parametrize('damage',['private','mask','rng','broadcast','optimizer','steps','coverage'])
def test_incomplete_checkpoint_rejected(tmp_path,damage):
    method=engine(tmp_path);train_round(method,0);method.aggregate();state=cpu_copy(method.state_dict())
    if damage=='private':del state['clients'][0][method.llm_names[0]]
    elif damage=='mask':state['masks'][0]['residual']=torch.tensor([999],dtype=torch.int64)
    elif damage=='rng':del state['mask_rng'][0]
    elif damage=='broadcast':
        name=method.llm_names[0];coords=method.selector.coordinates(state['masks'][0])[name]
        state['clients'][0][name][index_tuple(coords)]+=1
    elif damage=='optimizer':state['optimizer_states']={0:'stale moments'}
    elif damage=='steps':state['steps'][0]+=1
    else:state['union'][0]+=1
    before=cpu_copy(method.global_state)
    with pytest.raises(ValueError):method.load_state_dict(state)
    for name,value in before.items():assert torch.equal(value,method.global_state[name])


def test_queue_contract_uniform_rates_and_p_validation():
    from util.vlm.queue import parse_selective_queue as queue_args
    from util.vlm.queue import jobs
    args=parse_args(['--alg','fedspu_vlm']);recipe=contract(args)
    assert args.lr==args.projector_lr==2e-5 and args.micro_batch*args.accumulation==128
    assert recipe['selection_metric']=='P_val' and recipe['lora'] is None
    plan=list(jobs(queue_args(['--methods','fedspu_vlm'])));assert len(plan)==8 and sum(len(t) for _,t in plan)==24
    for _,trials in plan:
        for t in trials:
            args=parse_args(t['options']);assert args.lr==args.projector_lr==2e-5*t['lr_multiplier']
    for invalid in ('0','-1','1.1','nan'):
        with pytest.raises(ValueError):parse_args(['--alg','fedspu_vlm','--spu_target_fraction',invalid])
    with pytest.raises(ValueError):parse_args(['--selection_policy','balanced'])


def test_partial_round_cannot_be_saved_and_can_restore_complete_boundary(tmp_path):
    method=engine(tmp_path);saved=cpu_copy(method.state_dict())
    method.train_client(0,[[r] for r in records(2)],0)
    with pytest.raises(ValueError):method.state_dict()
    with pytest.raises(ValueError):method.aggregate()
    method.load_state_dict(saved)
    assert method.completed_rounds==0 and not method.pending and not method.seen
    train_round(method,0);method.aggregate()
    assert method.state_dict()['completed_rounds']==1
