"""The shared Adapter protocol: selection, complete state and fair fold reports."""
import copy
import json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from main_vlm import parse_args, run
from alg.VLM.unified_adapter import FedAvgAdapter
from alg.VLM.ditto_adapter import DittoAdapter
from alg.VLM.feddgga_adapter import FedDGGAAdapter
from network.VLM.unified_adapter import apply_adapter_scope
from tests.test_vlm_unified_adapter import args_for, records, TinyAdapter, native_like
from tools.vlm.summarize_vlm_unified import summarize, write_summary
from util.vlm.adapter_protocol import METHODS, VERSION, contract
from util.vlm.protocol import configure_precision, cpu_copy

ENGINES=dict(zip(METHODS,(FedAvgAdapter,DittoAdapter,FedDGGAAdapter)))


def metrics(value,count=1):
    return {kind:{'accuracy':value,'count':count} for kind in ('All','Open','Closed')}


@pytest.mark.parametrize('method',METHODS)
def test_objective_selection_strict_best_ties_stop_ref_and_common_test_checkpoint(tmp_path,method):
    Image.new('RGB',(4,5)).save(tmp_path/'image.png')
    args=args_for(tmp_path/method,alg=method,rounds=3,data_root=tmp_path)
    sources={0:{s:records(1) for s in ('train','validation','test')}}
    score={1:.5,2:.5005,3:.5005}
    observed=[]
    def evaluate_visible(engine,sources,args,split,completed,checkpoint,root):
        observed.append((split,completed))
        assert engine.completed_rounds==completed and not engine.seen
        x=score[completed]
        # A high first-round G would select round1 under the former balanced policy.
        g=({1:.9,2:.1,3:.1}[completed] if method=='ditto_vlm' else x)
        return {'G':metrics(g),'P':metrics(x),'clients':{'G':{0:metrics(g)},'P':{0:metrics(x)}}}
    with patch('main_vlm.evaluate_visible',side_effect=evaluate_visible):
        result=run(args,(sources,records(1),{}),{'synthetic':True},TinyAdapter)
    assert result['best_round']==2 and result['stopped_round']==3
    assert result['selection_metric']==('P_val' if method=='ditto_vlm' else 'G_val')
    assert observed==[('validation',1),('validation',2),('validation',3),('test',2)]
    last=torch.load(args.output/'last.pth',weights_only=False)
    best=torch.load(args.output/'best.pth',weights_only=False)
    assert best['round']==2 and last['selection']=={'best':.5005,'stop_ref':.5,'bad':2,'best_round':2}
    assert best['method']['contract']['version']==VERSION
    if method=='ditto_vlm':assert 'personal' in best['method'] and 'personal_optimizers' in best['method']
    if method=='feddgga_vlm':assert len(best['method']['ga']['history'])==2
    unseen=json.loads((args.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert unseen['round']==2 and unseen['checkpoint']=='best.pth'


def test_minimum_50_rounds_and_patience_40_in_actual_loop(tmp_path):
    Image.new('RGB',(4,5)).save(tmp_path/'image.png')
    args=args_for(tmp_path/'run',rounds=60,data_root=tmp_path,defer_test=True)
    sources={0:{s:records(1) for s in ('train','validation','test')}}
    result=run(args,(sources,records(1),{}),{'synthetic':True},TinyAdapter)
    assert result['best_round']==1 and result['stopped_round']==50
    last=torch.load(args.output/'last.pth',weights_only=False)
    assert last['finished'] and last['round']==50 and last['selection']['bad']==49
    assert not (args.output/'predictions/best').exists()


@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('damage',['empty_moments','bf16_moment','step','scheduler','nonfinite_parameter','old_protocol'])
def test_all_methods_reject_incomplete_shared_checkpoints_before_mutation(tmp_path,method,damage):
    args=args_for(tmp_path,alg=method,micro_batch=1,accumulation=1)
    configure_precision(args.seed);engine=ENGINES[method](args,TinyAdapter(args),{0:2})
    engine.train_client(0,[[r] for r in records(2)],0)
    if method=='feddgga_vlm':engine.observe_client_validation(0,metrics(.5),0.)
    engine.aggregate()
    if method=='feddgga_vlm':engine.adjust_aggregation_weights(0,{0:metrics(.5)})
    state=cpu_copy(engine.state_dict())
    if damage=='empty_moments':state['optimizers'][0]['state'].clear()
    elif damage=='bf16_moment':
        state['optimizers'][0]['state'][0]['exp_avg']=state['optimizers'][0]['state'][0]['exp_avg'].bfloat16()
    elif damage=='step':state['optimizers'][0]['state'][0]['step'].add_(1)
    elif damage=='scheduler':state['optimizers'][0]['param_groups'][0]['lr']=1.
    elif damage=='nonfinite_parameter':next(iter(state['global'].values())).fill_(float('nan'))
    else:state['contract']['version']='vlm_mistral_adapter_fp32_v1'
    before=cpu_copy(engine.params)
    with pytest.raises(ValueError):engine.load_state_dict(state)
    for n,p in engine.params.items():assert torch.equal(p,before[n])


def test_three_methods_share_exact_initial_adapter_and_pretrained_projector():
    template=native_like();states=[]
    for method in METHODS:
        model=copy.deepcopy(template)
        apply_adapter_scope(model,method,seed=27,expected_layers=2)
        states.append({n:cpu_copy(p) for n,p in model.named_parameters() if p.requires_grad})
    for state in states[1:]:
        assert state.keys()==states[0].keys()
        for n,p in state.items():assert torch.equal(p,states[0][n])
    malformed=native_like();malformed.model.mm_projector[1]=torch.nn.ReLU()
    weights=cpu_copy(malformed.state_dict())
    with pytest.raises(ValueError,match='Projector'):apply_adapter_scope(malformed,METHODS[0],27,2)
    for n,p in malformed.state_dict().items():assert torch.equal(p,weights[n])


def make_report(root,fold,method='ditto_vlm',factor=1.):
    directory=root/'llava_med'/method/f'unseen{fold}_seed0'
    trial=directory/f'lr{factor:g}';trial.mkdir(parents=True)
    args=parse_args(['--alg',method,'--unseen',str(fold),'--lr',str(factor*5e-5),
                     '--projector_lr',str(factor*2e-5)])
    recipe=contract(args);score=(fold+1)/10
    efficiency={'params':'176.2M(2.32%)','inference_params':'88.1M(1.16%)','communication_bytes':100,
                'final_evaluation_bytes':0,'peak_cuda_bytes':1024}
    result={'protocol':recipe,'model':{'sha256':'fixed'},'implementation':{'sha256':'fixed'},
            'data':{'protocol':'fixed_split','manifest_sha256':'fixed_manifest','fold_sha256':str(fold)},
            'seed':0,'selection_metric':recipe['selection_metric'],'fold':fold,'smoke_samples':0,
            'G':score,'P':score,'U':score,'O':score,'best_round':fold+1,'stopped_round':50,
            'metrics':{k:metrics(score,fold+1) for k in ('G','P','U','O')},
            'efficiency_at_best':efficiency,'efficiency_at_stop':efficiency}
    (trial/'result.json').write_text(json.dumps(result))
    selection={'selected_trial':str(trial),'selected_lr_multiplier':factor,'selection_policy':'objective',
               'search_communication_bytes':300,'search_rounds':150}
    (directory/'selection.json').write_text(json.dumps(selection))
    return trial/'result.json'


def test_fold_averages_report_all_question_types_costs_and_partial_status(tmp_path):
    for fold,factor in enumerate((.3,1.,3.,1.)):make_report(tmp_path,fold,factor=factor)
    rows=summarize(tmp_path);assert len(rows)==1
    row=rows[0]
    assert row['complete_4_fold_result'] and row['P_All']==row['U_Open']==row['O_Closed']==.25
    assert row['P_All_samples']==10 and row['selection_metric']=='P_val'
    assert row['comm_actual_sum_bytes']==400 and row['search_total_bytes']==1200
    write_summary(tmp_path,rows)
    report=(tmp_path/'summary.md').read_text()
    assert 'P_val' in report and 'Comm. best GiB' in report and 'N Closed' in report and 'Inference Params' in report
    path=tmp_path/'llava_med/ditto_vlm/unseen3_seed0/lr1/result.json'
    result=json.loads(path.read_text());result['smoke_samples']=1;path.write_text(json.dumps(result))
    row=summarize(tmp_path)[0];assert not row['complete_4_fold_result'] and row['completed_folds']==3


@pytest.mark.parametrize('field',['model','implementation','optimizer','policy','data_split'])
def test_summary_rejects_incompatible_folds(tmp_path,field):
    make_report(tmp_path,0);path=make_report(tmp_path,1)
    result=json.loads(path.read_text())
    if field in ('model','implementation'):result[field]['sha256']='different'
    elif field=='optimizer':result['protocol']['optimizer']['weight_decay']=.01
    elif field=='data_split':result['data']['manifest_sha256']='different'
    else:result['selection_metric']='balanced_val'
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):summarize(tmp_path)
