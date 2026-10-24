"""Ditto's fixed center, two independent branches, exact resume and actual costs."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from alg.VLM.ditto_adapter import DittoAdapter, add_proximal_gradient
from alg.VLM.unified_adapter import FedAvgAdapter
from main_vlm import parse_args,run
from tests.test_vlm_unified_adapter import TinyAdapter,args_for,records,native_like
from network.VLM.unified_adapter import apply_adapter_scope
from util.vlm.protocol import ROOT,configure_precision,cpu_copy
from util.vlm.adapter_protocol import contract,DITTO_REFERENCE


def make_engine(path,counts,method='ditto_vlm',**options):
    args=args_for(path,alg=method,**options)
    configure_precision(args.seed)
    model=TinyAdapter(args)
    return (DittoAdapter if method=='ditto_vlm' else FedAvgAdapter)(args,model,counts)


def batches(count,size=1):
    rows=records(count)
    return [rows[i:i+size] for i in range(0,count,size)]


def test_proximal_gradient_matches_author_code_and_summed_objective():
    path=ROOT/'archive/reference/VLM/code/Adapter/ditto'/DITTO_REFERENCE['source_file']
    if not path.exists():pytest.skip('The requested Ditto reference checkout is required')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==DITTO_REFERENCE['source_sha256']
    tree=ast.parse(path.read_text())
    expression=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='eff_grad' for t in n.targets)
        and 'self.lam' in ast.unparse(n.value))
    released=compile(ast.Expression(expression),str(path),'eval')
    parameters={'decoder.adapter.weight':nn.Parameter(torch.tensor([[1.,-2.],[.4,.7]])),
                'mm_projector.bias':nn.Parameter(torch.tensor([.2,-.3]))}
    anchor={n:torch.full_like(p,.1,requires_grad=True) for n,p in parameters.items()}
    for p in parameters.values():p.grad=torch.full_like(p,.25)
    expected=[];coefficient=.7
    for p,a in zip(parameters.values(),anchor.values()):
        server=SimpleNamespace(lam=coefficient,local_models=[[p.detach().numpy()]],global_model=[a.detach().numpy()])
        expected.append(eval(released,{'self':server,'grads':(None,[p.grad.numpy()]),'idx':0,'layer':0}))
    value=add_proximal_gradient(parameters,anchor,coefficient)
    expected_value=coefficient/2*sum(float(((p.detach()-anchor[n].detach())**2).sum()) for n,p in parameters.items())
    assert value==pytest.approx(expected_value)
    for p,g in zip(parameters.values(),expected):torch.testing.assert_close(p.grad,torch.from_numpy(g))
    assert all(a.grad is None for a in anchor.values())
    before=cpu_copy({n:p.grad for n,p in parameters.items()})
    assert add_proximal_gradient(parameters,None,0.)==0
    for n,p in parameters.items():assert torch.equal(p.grad,before[n])


def test_branch_initialization_storage_and_common_adapter_init(tmp_path):
    engine=make_engine(tmp_path,{0:2,1:3})
    for name,value in engine.global_state.items():
        for client in engine.counts:
            private=engine.personal_states[client][name]
            assert torch.equal(value,private) and value.data_ptr()!=private.data_ptr()
        assert engine.personal_states[0][name].data_ptr()!=engine.personal_states[1][name].data_ptr()
    assert engine.optimizers[0] is not engine.personal_optimizers[0]
    assert engine.personal_optimizers[0] is not engine.personal_optimizers[1]
    initial=native_like()
    first,second=copy.deepcopy(initial),copy.deepcopy(initial)
    apply_adapter_scope(first,'fedavgadapter_vlm',19,2)
    apply_adapter_scope(second,'ditto_vlm',19,2)
    for (name,p),(other,q) in zip(first.named_parameters(),second.named_parameters()):
        assert name==other and torch.equal(p,q)


@pytest.mark.parametrize('optimizer_device',['model','cpu'])
def test_private_work_and_lambda_do_not_change_fedavg_upload_trajectory(tmp_path,optimizer_device):
    histories={}
    for method,coefficient in [('fedavgadapter_vlm',1.),('ditto_vlm',0.),('ditto_vlm',1.)]:
        engine=make_engine(tmp_path,{0:2,1:3},method,optimizer_device=optimizer_device,
                           ditto_lambda=coefficient,micro_batch=1,accumulation=1,rounds=3)
        history=[]
        for round_idx in range(3):
            for client,count in engine.counts.items():engine.train_client(client,batches(count),round_idx)
            personal=cpu_copy(engine.personal_states) if method=='ditto_vlm' else None
            engine.aggregate()
            if personal:
                for client in personal:
                    for name,p in personal[client].items():assert torch.equal(p,engine.personal_states[client][name])
            history.append(cpu_copy(engine.global_state))
        histories[(method,coefficient)]=(history,engine)
    reference,baseline=histories[('fedavgadapter_vlm',1.)]
    for coefficient in (0.,1.):
        history,engine=histories[('ditto_vlm',coefficient)]
        for expected,current in zip(reference,history):
            for name,p in expected.items():assert torch.equal(p,current[name]),name
        for client,state in baseline.optimizers.items():
            for index,moment in state['state'].items():
                for name,value in moment.items():assert torch.equal(value,engine.optimizers[client]['state'][index][name])
        assert engine.communication==baseline.communication
        for client in engine.counts:
            assert engine.steps[client]==engine.personal_steps[client]==3*engine.counts[client]
            assert engine.images[client]==engine.personal_images[client]==3*engine.counts[client]
            for key in engine.personal_optimizers[client]['state']:
                private=engine.personal_optimizers[client]['state'][key]
                shared=engine.optimizers[client]['state'][key]
                for field in ('exp_avg','exp_avg_sq'):
                    assert private[field].dtype==torch.float32 and private[field].data_ptr()!=shared[field].data_ptr()
    local=histories[('ditto_vlm',0.)][1]
    regularized=histories[('ditto_vlm',1.)][1]
    assert any(not torch.equal(p,regularized.personal_states[c][n])
               for c,s in local.personal_states.items() for n,p in s.items())


def test_round_start_anchor_and_private_projector_survive_broadcast(tmp_path):
    engine=make_engine(tmp_path,{0:3,1:2},micro_batch=1,accumulation=1)
    anchor=cpu_copy(engine.global_state);uploads={};centers=[]
    original_step=engine._optimizer_step;original_train=engine._train_branch
    def step(client,branch,count,center):
        if branch=='personal':
            for name,p in center.items():
                assert torch.equal(p.cpu(),anchor[name]) and not p.requires_grad
            centers.append(client)
        return original_step(client,branch,count,center)
    def train(client,loader,branch):
        value,stats=original_train(client,loader,branch)
        if branch=='upload':uploads[client]=cpu_copy(value)
        return value,stats
    with patch.object(engine,'_optimizer_step',side_effect=step),patch.object(engine,'_train_branch',side_effect=train):
        for client,count in engine.counts.items():engine.train_client(client,batches(count),0)
    assert centers==[0,0,0,1,1]
    assert any(not torch.equal(p,anchor[n]) for n,p in uploads[0].items())
    private=cpu_copy(engine.personal_states);engine.aggregate()
    for name,p in engine.global_state.items():torch.testing.assert_close(p,.6*uploads[0][name]+.4*uploads[1][name])
    for client in engine.counts:
        for name,p in private[client].items():assert torch.equal(p,engine.personal_states[client][name])
        engine.personal_model(client)
        for name,p in engine.params.items():assert torch.equal(p.cpu(),private[client][name])
        assert any(not torch.equal(p,engine.global_state[n]) for n,p in private[client].items() if 'mm_projector.' in n)
    engine.global_model(True)
    for name,p in engine.params.items():assert torch.equal(p.cpu(),engine.global_state[name])
    assert engine.communication['evaluation_upload']==engine.communication['evaluation_download']==0


def test_personal_dataloader_does_not_perturb_common_upload_shuffle(tmp_path):
    from datautil.vlm.vlm_unified import loader
    Image.new('RGB',(7,5),'white').save(tmp_path/'image.png')
    histories=[]
    for method in ('fedavgadapter_vlm','ditto_vlm'):
        engine=make_engine(tmp_path,{0:5,2:3},method,data_root=tmp_path,micro_batch=2,accumulation=2)
        history=[]
        for round_idx in range(2):
            for client,count in engine.counts.items():
                engine.train_client(client,loader(records(count),engine.args,client,round_idx),round_idx)
            engine.aggregate();history.append(cpu_copy(engine.global_state))
        histories.append(history)
    for shared,personalized in zip(*histories):
        for name,value in shared.items():assert torch.equal(value,personalized[name])


def test_token_accumulation_adds_one_unscaled_proximal_term_per_update(tmp_path):
    engine=make_engine(tmp_path,{0:5},ditto_lambda=.7,accumulation=4,toy_amp=False)
    reference=make_engine(tmp_path,{0:5},ditto_lambda=.7,accumulation=4,toy_amp=False)
    for name in engine.params:
        engine.personal_states[0][name].add_(.1)
        reference.personal_states[0][name].add_(.1)
    engine.personal_steps[0]=1  # Isolate a nonzero-LR update, past the first warmup step.
    engine.model.train_mode=engine.model.eval
    solution,stats=engine._train_branch(0,batches(5,2),'personal')
    reference._load(reference.personal_states[0]);reference.model.eval()
    loss,tokens,_=reference.model.loss_sum(records())
    penalty=.7/2*sum((p-reference.global_state[n]).square().sum() for n,p in reference.params.items())
    objective=loss/tokens+penalty;objective.backward()
    torch.nn.utils.clip_grad_norm_(list(reference.params.values()),1.)
    optimizer=torch.optim.AdamW([
        {'params':[p for n,p in reference.params.items() if 'mm_projector.' not in n],'lr':5e-5},
        {'params':[p for n,p in reference.params.items() if 'mm_projector.' in n],'lr':2e-5},
    ],betas=(.9,.999),eps=1e-8,weight_decay=0.)
    optimizer.step()
    assert stats['optimizer_steps']==1 and stats['answer_tokens']==52
    assert stats['proximal_mean_per_step']==pytest.approx(float(penalty.detach()),rel=2e-6)
    for name,p in reference.params.items():torch.testing.assert_close(solution[name],p,rtol=2e-6,atol=1e-7)
    for index,state in optimizer.state_dict()['state'].items():
        torch.testing.assert_close(state['exp_avg'],engine.personal_optimizers[0]['state'][index]['exp_avg'],rtol=2e-5,atol=1e-7)


def test_private_optimizer_budget_parameters_and_communication_are_reported(tmp_path):
    engine=make_engine(tmp_path,{0:2,1:3},micro_batch=1,accumulation=1)
    for client,count in engine.counts.items():engine.train_client(client,batches(count),0)
    engine.aggregate();result=engine.efficiency()
    single=sum(p.numel() for p in engine.params.values())
    assert result['trainable_parameters']==2*single
    assert result['shared_parameters']==result['private_parameters_per_client']==result['inference_trainable_parameters']==single
    assert result['client_steps']=={0:4,1:6} and result['client_train_QA']=={0:4,1:6}
    assert result['communication_bytes']==2*2*single*4
    for client,count in engine.counts.items():
        for branch in ('upload','personal'):
            assert result['branch_training'][client][branch]['epochs']==1
            assert result['branch_training'][client][branch]['steps']==count


def test_resume_restores_both_branches_and_adam_with_dropout(tmp_path):
    Image.new('RGB',(7,5),'white').save(tmp_path/'image.png')
    data=({0:{s:records() for s in ('train','validation','test')},
           1:{s:records(3) for s in ('train','validation','test')}},records(2),{'counts':{0:5,1:3}})
    args=args_for(tmp_path/'resume',alg='ditto_vlm',data_root=tmp_path,ditto_lambda=.7)
    assert run(args,data,{'synthetic':True},TinyAdapter,stop_after=2) is None
    args.resume=True;torch.rand(173)
    result=run(args,data,{'synthetic':True},TinyAdapter)
    other=args_for(tmp_path/'direct',alg='ditto_vlm',data_root=tmp_path,ditto_lambda=.7)
    run(other,data,{'synthetic':True},TinyAdapter)
    resumed=torch.load(args.output/'last.pth',weights_only=False)['method']
    direct=torch.load(other.output/'last.pth',weights_only=False)['method']
    for name,p in resumed['global'].items():assert torch.equal(p,direct['global'][name])
    for client in resumed['personal']:
        for name,p in resumed['personal'][client].items():assert torch.equal(p,direct['personal'][client][name])
        for key in ('optimizers','personal_optimizers'):
            for index,moment in resumed[key][client]['state'].items():
                for name,value in moment.items():assert torch.equal(value,direct[key][client]['state'][index][name])
    assert result['selection_metric']=='P_val' and result['stopped_round']==4
    best=torch.load(args.output/'best.pth',weights_only=False)['method']
    assert 'personal' in best and 'personal_optimizers' in best
    structure=json.loads((args.output/'model_structure.json').read_text())
    assert structure['parameter_branches']['personal']['private']
    assert any('mm_projector.' in n for n in structure['parameter_branches']['personal']['parameters'])
    record=json.loads((args.output/'predictions/best/test/P_client0.jsonl').read_text().splitlines()[0])
    assert record['method']=='ditto_vlm' and record['capability']=='P' and record['checkpoint']=='best.pth'


@pytest.mark.parametrize('damage',['projector','missing_optimizer','bad_moment','step','lambda'])
def test_rejects_incomplete_or_incompatible_private_checkpoint(tmp_path,damage):
    engine=make_engine(tmp_path,{0:2},micro_batch=1,accumulation=1)
    engine.train_client(0,batches(2),0);engine.aggregate()
    state=cpu_copy(engine.state_dict());other=make_engine(tmp_path,{0:2},micro_batch=1,accumulation=1)
    if damage=='projector':del state['personal'][0][next(n for n in state['personal'][0] if 'mm_projector.' in n)]
    elif damage=='missing_optimizer':state['personal_optimizers'][0]['state'].clear()
    elif damage=='bad_moment':state['personal_optimizers'][0]['state'][0]['exp_avg']=state['personal_optimizers'][0]['state'][0]['exp_avg'].bfloat16()
    elif damage=='step':state['personal_steps'][0]-=1
    else:other.args.ditto_lambda=.5
    before=cpu_copy(other.global_state)
    with pytest.raises(ValueError):other.load_state_dict(state)
    for name,p in before.items():assert torch.equal(p,other.global_state[name])


def test_incomplete_branch_cannot_be_saved_or_aggregated(tmp_path):
    engine=make_engine(tmp_path,{0:2},micro_batch=1,accumulation=1)
    original=engine._train_branch
    def fail(client,loader,branch):
        if branch=='personal':raise RuntimeError('interrupted private branch')
        return original(client,loader,branch)
    with patch.object(engine,'_train_branch',side_effect=fail):
        with pytest.raises(RuntimeError,match='interrupted'):engine.train_client(0,batches(2),0)
    with pytest.raises(ValueError,match='complete'):engine.state_dict()
    with pytest.raises(RuntimeError,match='partially'):engine.aggregate()


def test_ditto_cli_queue_and_fingerprint(tmp_path):
    from util.vlm.queue import parse_adapter_queue as queue_args
    from util.vlm.queue import jobs
    args=parse_args(['--alg','ditto_vlm','--ditto_lambda','.25'])
    value=contract(args)
    assert value['ditto']['lambda']==.25 and value['budget']['total_local_epochs_per_client']==2
    assert value['selection_metric']=='P_val'
    plan=list(jobs(queue_args(['--methods','ditto_vlm','--ditto_lambda','.25'])))
    assert len(plan)==8 and sum(len(t) for _,t in plan)==24
    for _,trials in plan:
        for trial in trials:
            parsed=parse_args(trial['options'])
            assert parsed.alg=='ditto_vlm' and parsed.ditto_lambda==.25
            assert parsed.lr==trial['lr_multiplier']*5e-5
    for bad in ('-1','nan','inf'):
        with pytest.raises(ValueError):parse_args(['--alg','ditto_vlm','--ditto_lambda',bad])
