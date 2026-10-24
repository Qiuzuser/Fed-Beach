"""Native Selective contracts, independent gradient/update oracles and recovery."""
import copy
import itertools
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from transformers import MistralConfig,MistralForCausalLM

from main_vlm import parse_args,run
from alg.VLM.unified_selective import SelectiveVLM
from network.VLM.unified_selective import apply_selective_scope,block_index
from tests.test_vlm_fedspu import TinyFedSPU,records
from util.common.layer_selection import choose_layers
from util.vlm.selective_optimization import SpiderRoundAdamW
from util.vlm.selective_protocol import METHODS,contract
from util.vlm.protocol import configure_precision,cpu_copy,schedule_scale


def arguments(path,method='selectivelayer_vlm',**changes):
    args=parse_args(['--alg',method,'--device','cpu','--rounds','3','--smoke_samples','4',
        '--micro_batch','1','--accumulation','2','--output',str(path)])
    for key,value in changes.items():setattr(args,key,value)
    return args


class TinySelective(TinyFedSPU):
    def __init__(self,args):
        nn.Module.__init__(self);self.args=args
        cfg=MistralConfig(hidden_size=8,intermediate_size=16,num_hidden_layers=4,num_attention_heads=2,
            num_key_value_heads=1,vocab_size=4,sliding_window=None,attention_dropout=0.)
        cfg.mm_hidden_size=4
        self.hf_model=MistralForCausalLM(cfg)
        self.hf_model.model.mm_projector=nn.Sequential(nn.Linear(4,8),nn.GELU(),nn.Linear(8,8))
        self.hf_model.model.vision_stub=nn.Linear(4,4)
        before={n:id(p) for n,p in self.hf_model.named_parameters()}
        self.reference_parameters,self.layout=apply_selective_scope(self.hf_model,args.alg,args.seed,4)
        assert before=={n:id(p) for n,p in self.hf_model.named_parameters()}
        if not getattr(args,'toy_amp',True):self.float()


def engine(path,method='selectivelayer_vlm',**changes):
    args=arguments(path,method,**changes);configure_precision(args.seed)
    return SelectiveVLM(args,TinySelective(args),{0:2,1:4})


def loaders(method):return {c:[[r] for r in records(n)] for c,n in method.counts.items()}


def complete_round(method,t):
    batches=loaders(method);method.prepare_round(t,batches)
    for c,data in batches.items():method.train_client(c,data,t)
    method.aggregate()


def test_all_three_contracts_and_72_trial_queue():
    from util.vlm.queue import parse_selective_queue as queue_args
    from util.vlm.queue import jobs
    plan=list(jobs(queue_args([])))
    assert len(plan)==24 and sum(len(trials) for _,trials in plan)==72
    assert set(METHODS)=={'selectivelayer_vlm','fedspu_vlm','spider_vlm'}
    for _,trials in plan:
        for trial in trials:
            args=parse_args(trial['options']);recipe=contract(args)
            assert args.lr==args.projector_lr==2e-5*trial['lr_multiplier']
            assert args.micro_batch*args.accumulation==128
            assert recipe['selection_metric']==('P_val' if args.alg=='fedspu_vlm' else 'G_val')
            assert recipe['lora'] is None and 'rebuild_per_client_per_round' in recipe['optimizer']['lifecycle']
    for bad in ('-1','nan','inf'):
        with pytest.raises(ValueError):parse_args(['--alg','selectivelayer_vlm','--sel_balance',bad])
    with pytest.raises(ValueError):parse_args(['--alg','selectivelayer_vlm','--lr','1e-4'])
    with pytest.raises(ValueError):parse_args(['--selection_policy','balanced'])


def test_full_epoch_probe_matches_independent_gradients_without_updates(tmp_path):
    method=engine(tmp_path,toy_amp=False)
    before=cpu_copy(method.model.state_dict());reference=copy.deepcopy(method.model)
    scores={}
    for c,batches in loaders(method).items():
        row=torch.zeros(4)
        for batch in batches:
            reference.zero_grad(set_to_none=True)
            loss,count,_=reference.loss_sum(batch);(loss/count).backward()
            for name,p in reference.named_parameters():
                i=block_index(name)
                if i is not None:row[i]+=p.grad.square().sum()
        scores[c]=row
    rng=torch.get_rng_state().clone()
    method.prepare_round(0,loaders(method))
    assert torch.equal(rng,torch.get_rng_state())
    for name,value in before.items():assert torch.equal(value,method.model.state_dict()[name])
    for c,row in scores.items():
        torch.testing.assert_close(torch.tensor(method.last_scores[c]),row,rtol=1e-6,atol=1e-8)
        assert len(method.selected[c])==2
    assert not any(method.steps.values()) and method.optimizer is None
    assert all(p.grad is None for p in method.model.parameters())
    with pytest.raises(ValueError):method.state_dict()


def test_joint_selection_released_objective_matches_exhaustive_two_block_budget():
    scores=np.array([[3.,1.,0.2,0.1],[0.1,0.2,3.,1.],[0.1,2.,0.2,2.]])
    strength=.5
    def objective(selections):
        return sum(scores[i,list(v)].sum() for i,v in enumerate(selections))-strength*sum(
            len(set(selections[i])^set(selections[j])) for i in range(3) for j in range(i+1,3))
    actual=choose_layers(scores,[2,2,2],strength)
    expected=max(objective(s) for s in itertools.product(list(itertools.combinations(range(4),2)),repeat=3))
    assert objective(actual)==pytest.approx(expected)


def test_layer_contribution_aggregation_union_broadcast_and_frozen_weights(tmp_path):
    method=engine(tmp_path,accumulation=1)
    frozen={n:cpu_copy(p) for n,p in method.model.named_parameters() if not p.requires_grad}
    for t in range(2):
        before=cpu_copy(method.global_state)
        method.prepare_round(t,loaders(method));method.selected={0:[0,1],1:[1,2]}
        updates={}
        for c,batches in loaders(method).items():
            method.train_client(c,batches,t);updates[c]=cpu_copy(method.pending[c])
            for n,p in method.params.items():
                if block_index(n) not in method.selected[c] and n not in method.projector_names:
                    assert torch.equal(p,before[n]) and p.grad is None and not p.requires_grad
            assert method.last_components[c]['adam_step_max']==method.counts[c]
            assert method.last_components[c]['ending_lr']==method.args.lr*schedule_scale((t+1)*method.counts[c]-1,3*method.counts[c])
        method.aggregate()
        for n,value in method.global_state.items():
            clients=[c for c in method.counts if n in updates[c]]
            expected=before[n] if not clients else sum(updates[c][n]*method.counts[c]/sum(method.counts[k] for k in clients) for c in clients)
            torch.testing.assert_close(value,expected)
        assert method.last_aggregation['broadcast_block_union']==[0,1,2]
        assert method.optimizer is None
        for c in method.counts:
            method.personal_model(c)
            for n,p in method.params.items():assert torch.equal(p,method.global_state[n])
    for n,p in method.model.named_parameters():
        if n in frozen:assert torch.equal(p,frozen[n])
    expected_upload=2*(2*4*4+sum(sum(v.numel()*4 for v in s.values()) for s in updates.values()))
    expected_down=2*(2*2*8+2*method.last_aggregation['broadcast_parameters']*4)
    assert method.communication['upload']==expected_upload and method.communication['download']==expected_down
    assert sum(v['QA'] for v in method.probe_costs.values())==12


def oracle_rank(tensor):
    x=tensor.abs()
    if not x.any():return torch.zeros_like(x)
    if x.numel()==1 or x.std()==0:return torch.full_like(x,.5)
    return torch.sigmoid((x-x.mean())/x.std())


def test_spider_every_step_matches_independent_signed_sum_anchor_oracle():
    anchors={'hf_model.model.layers.3.mlp.up_proj.weight':torch.tensor([[.1,-.4,.6],[-.1,.3,-.7]]),
             'hf_model.model.mm_projector.0.bias':torch.tensor([.3,.3,.3])}
    actual={n:nn.Parameter(v.clone()+.02) for n,v in anchors.items()}
    expected={n:nn.Parameter(v.detach().clone()) for n,v in actual.items()}
    before=cpu_copy(actual);sums={n:torch.zeros_like(v) for n,v in anchors.items()}
    optimizer=torch.optim.AdamW(expected.values(),lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    worker=SpiderRoundAdamW(actual,anchors,2e-5)
    try:
        for step in range(3):
            gradients={n:torch.arange(v.numel()).reshape(v.shape).float()-step*3 for n,v in actual.items()}
            for count in (2,3):
                sum((v*gradients[n]*count).sum() for n,v in actual.items()).backward()
            for n,v in expected.items():v.grad=gradients[n].clone()
            torch.nn.utils.clip_grad_norm_(list(expected.values()),1.)
            for n,p in expected.items():sums[n].add_(p.grad)
            optimizer.step()
            with torch.no_grad():
                for n,p in expected.items():
                    g,i=oracle_rank(sums[n]),oracle_rank(anchors[n])
                    mask=torch.where(g>i,g/(g+i).clamp_min(1e-30),0.)
                    if (mask>0).any():mask=(mask/mask[mask>0].mean()).clamp(max=1)
                    p.copy_(mask*p+(1-mask)*anchors[n])
            worker.step(5,2e-5);optimizer.zero_grad(set_to_none=True)
            for n,p in actual.items():
                torch.testing.assert_close(p,expected[n],rtol=0,atol=0)
                assert p.dtype==torch.float32 and p.grad is None
                torch.testing.assert_close(worker.grad_sums[n],sums[n],rtol=0,atol=0)
        assert any(not torch.equal(before[n],p) for n,p in actual.items())
        assert all(s['exp_avg'].dtype==s['exp_avg_sq'].dtype==torch.float32 for s in worker.optimizer.state.values())
    finally:worker.close()


@pytest.mark.parametrize('method_name',['selectivelayer_vlm','spider_vlm'])
@pytest.mark.parametrize('optimizer_device',['model','cpu'])
def test_round_reset_schedule_dense_history_and_resume(tmp_path,method_name,optimizer_device):
    method=engine(tmp_path,method_name,optimizer_device=optimizer_device)
    complete_round(method,0);saved=cpu_copy(method.state_dict());complete_round(method,1)
    reference=cpu_copy(method.global_state)
    method.load_state_dict(saved);complete_round(method,1)
    for name,value in reference.items():assert torch.equal(value,method.global_state[name])
    assert method.state_dict()['optimizer_states']=={} and method.optimizer is None
    if method_name=='spider_vlm':
        for n,p in method.anchor.items():assert torch.equal(p,saved['anchor'][n])
        size=sum(p.numel()*4 for p in method.params.values())
        assert method.communication['upload']==method.communication['download']==2*2*size
        assert all('mm_projector.' in n or block_index(n) in (2,3) for n in method.params)
        assert method.last_components[0]['spider_auxiliary_bytes']==3*size


@pytest.mark.parametrize('method_name',['selectivelayer_vlm','spider_vlm'])
@pytest.mark.parametrize('damage',['global','anchor','steps','optimizer','selection','probe'])
def test_corrupt_resume_rejected_before_mutation(tmp_path,method_name,damage):
    method=engine(tmp_path,method_name);complete_round(method,0)
    state=cpu_copy(method.state_dict());before=cpu_copy(method.params)
    if damage=='global':next(iter(state['global'].values())).fill_(float('nan'))
    elif damage=='anchor':
        if state['anchor'] is None:state['anchor']={}
        else:next(iter(state['anchor'].values())).add_(1.)
    elif damage=='steps':state['steps'][1]+=1
    elif damage=='optimizer':state['optimizer_states']={0:'stale'}
    elif damage=='selection':state['selected'][1]=[0]
    else:state['probe_costs'][1]['QA']+=1
    with pytest.raises(ValueError):method.load_state_dict(state)
    for name,value in before.items():assert torch.equal(method.params[name],value)


@pytest.mark.parametrize('method_name',['selectivelayer_vlm','spider_vlm'])
def test_partial_round_recovery_and_unseen_data_never_probed(tmp_path,method_name):
    method=engine(tmp_path,method_name);saved=cpu_copy(method.state_dict())
    method.prepare_round(0,loaders(method))
    def broken():
        yield records(1)
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError,match='interrupted'):method.train_client(0,broken(),0)
    with pytest.raises(ValueError):method.state_dict()
    with pytest.raises(ValueError):method.aggregate()
    method.load_state_dict(saved);complete_round(method,0)
    assert method.completed_rounds==1


@pytest.mark.parametrize('method_name',['selectivelayer_vlm','spider_vlm'])
def test_runner_resume_matches_uninterrupted_weights_and_selection(tmp_path,method_name):
    Image.new('RGB',(9,6)).save(tmp_path/'image.png')
    sources={0:{s:records(2) for s in ('train','validation','test')}}
    common=(sources,records(1),{})
    args=arguments(tmp_path/'continuous',method_name,data_root=tmp_path,defer_test=True)
    run(args,common,{'synthetic':True},TinySelective)
    args=arguments(tmp_path/'resume',method_name,data_root=tmp_path,defer_test=True)
    run(args,common,{'synthetic':True},TinySelective,stop_after=1)
    args.resume=True
    run(args,common,{'synthetic':True},TinySelective)
    states=[torch.load(tmp_path/folder/'last.pth',weights_only=False) for folder in ('continuous','resume')]
    assert states[0]['selection']==states[1]['selection']
    for n,v in states[0]['method']['global'].items():assert torch.equal(v,states[1]['method']['global'][n])
    for field in ('selected','last_scores','ever','steps','images','tokens','communication'):
        assert states[0]['method'][field]==states[1]['method'][field]


def test_selective_summary_reports_fold_mean_activity_and_probe_costs(tmp_path):
    from tools.vlm.summarize_vlm_unified import summarize,write_summary
    for method_name in METHODS:
        for fold in range(4):
            directory=tmp_path/'llava_med'/method_name/f'unseen{fold}_seed0'
            trial=directory/'lr_1';trial.mkdir(parents=True)
            metric='P_val' if method_name=='fedspu_vlm' else 'G_val'
            recipe=contract(parse_args(['--alg',method_name]))
            activity={'cumulative_global_parameters':1000+fold,
                      'probe_costs':{0:{'QA':10,'seconds':2.}} if method_name=='selectivelayer_vlm' else {}}
            if method_name=='fedspu_vlm':
                activity={'cumulative_global_LLM_union':900+fold,'selector':{'projector_parameters':100}}
            eff={'params':'0.1M(0.1%)','inference_trainable_parameters':1000+fold,'reference_parameters':10000,
                 'communication_bytes':100,'final_evaluation_bytes':0,'peak_cuda_bytes':256,
                 'trainable_parameters':500,'activity':activity}
            scores={k:{'accuracy':.5,'count':3} for k in ('All','Open','Closed')}
            result={'protocol':recipe,'selection_metric':metric,'fold':fold,'seed':0,'smoke_samples':0,
                    'G':.5,'P':.5,'U':.5,'O':.5,'best_round':2,'stopped_round':3,
                    'metrics':{k:scores for k in ('G','P','U','O')},'efficiency_at_best':eff,'efficiency_at_stop':eff}
            (trial/'result.json').write_text(json.dumps(result))
            selection={'selected_trial':str(trial),'selected_lr_multiplier':1.,'selection_policy':'objective',
                       'search_communication_bytes':300,'search_rounds':9,'search_client_seconds':6.}
            (directory/'selection.json').write_text(json.dumps(selection))
    summary=summarize(tmp_path);assert len(summary)==3
    for row in summary:
        assert row['complete_4_fold_result'] and row['cumulative_touched_best_mean']==1001.5
        assert row['cumulative_touched_stop_mean']==1001.5 and row['active_parameters_mean']==500
        assert row['probe_train_QA_to_stop']==(40 if row['method']=='selectivelayer_vlm' else 0)
        assert row['search_client_seconds']==24 and row['teacher_forward_QA']==0
    write_summary(tmp_path,summary)
    assert 'Selective 更新预算' in (tmp_path/'summary.md').read_text()
    assert 'probe_train_QA_to_stop' in (tmp_path/'summary.csv').read_text()
    path=tmp_path/'llava_med'/'spider_vlm'/'unseen0_seed0'/'lr_1'/'result.json'
    bad=json.loads(path.read_text());bad['selection_metric']='P_val';path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='Selective result'):summarize(tmp_path)


@pytest.mark.parametrize('method_name',METHODS)
def test_role_selection_strict_best_and_same_checkpoint_final_scores(tmp_path,method_name):
    Image.new('RGB',(9,6)).save(tmp_path/'image.png')
    args=arguments(tmp_path/method_name,method_name,data_root=tmp_path,micro_batch=1,accumulation=1)
    sources={0:{s:records(2) for s in ('train','validation','test')}}
    calls=[]
    def score(value):return {k:{'accuracy':value,'count':2} for k in ('All','Open','Closed')}
    def evaluate(engine,sources,args,split,completed,checkpoint,root):
        assert not engine.seen and engine._active_client is None and engine.optimizer is None
        assert getattr(engine,'prepared_round',None) is None
        calls.append((split,completed))
        x={1:.5,2:.5005,3:.5005}[completed]
        g={1:.9,2:.1,3:.1}[completed] if method_name=='fedspu_vlm' else x
        return {'G':score(g),'P':score(x),'clients':{'G':{0:score(g)},'P':{0:score(x)}}}
    with patch('main_vlm.evaluate_visible',side_effect=evaluate):
        result=run(args,(sources,records(1),{}),{'synthetic':True},TinyFedSPU if method_name=='fedspu_vlm' else TinySelective)
    assert result['best_round']==2 and result['stopped_round']==3
    assert calls==[('validation',1),('validation',2),('validation',3),('test',2)]
    last=torch.load(args.output/'last.pth',weights_only=False)
    assert last['selection']==dict(best=.5005,stop_ref=.5,bad=2,best_round=2)
    prediction=json.loads((args.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert prediction['round']==2 and prediction['checkpoint']=='best.pth'
