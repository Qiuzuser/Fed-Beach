"""Shared v2 contracts, objective selection and complete persistent client state."""
import copy
import json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from alg.VLM.unified import FederatedVLM
from alg.VLM.unified_prompt import FederatedPrompt
from main_vlm import parse_args as lora_args,run as lora_run
from main_vlm import parse_args as prompt_args,run as prompt_run
from tests.test_vlm_unified import TinyVLM,samples
from tests.test_vlm_unified_prompt import TinyPrompt,records
from util.vlm.protocol import configure_precision,cpu_copy

METHODS=('fedavglora_vlm','fedsalora_vlm','fedpego_vlm','promptfl_vlm','fedpgp_vlm','trip_vlm')
PERSONAL=('fedsalora_vlm','fedpgp_vlm')


def setup(path,method,**changes):
    prompt=method in METHODS[3:]
    args=(prompt_args if prompt else lora_args)(['--alg',method,'--device','cpu','--output',str(path),
        '--smoke_samples','3','--rounds','3','--micro_batch','1','--accumulation','1'])
    for key,value in changes.items():setattr(args,key,value)
    return args,(TinyPrompt if prompt else TinyVLM),(FederatedPrompt if prompt else FederatedVLM),(
        records if prompt else samples),(prompt_run if prompt else lora_run)


@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('damage',['missing_moments','bf16_moment','adam_step','schedule','private','old_version'])
def test_rejects_damaged_resume_before_loading_any_parameters(tmp_path,method,damage):
    args,model_type,engine_type,rows,_=setup(tmp_path,method)
    configure_precision(args.seed);engine=engine_type(args,model_type(args),{0:2,1:3})
    for client,count in engine.counts.items():engine.train_client(client,[[r] for r in rows(count)],0)
    engine.aggregate();state=cpu_copy(engine.state_dict())
    if damage=='missing_moments':state['optimizers'][1]['state'].clear()
    elif damage=='bf16_moment':
        state['optimizers'][1]['state'][0]['exp_avg']=state['optimizers'][1]['state'][0]['exp_avg'].bfloat16()
    elif damage=='adam_step':state['optimizers'][1]['state'][0]['step'].add_(1)
    elif damage=='schedule':state['optimizers'][1]['param_groups'][0]['lr']=.123
    elif damage=='private':
        if engine.private_names:del state['private'][0][next(iter(engine.private_names))]
        else:state['private'][0]['unexpected_private']=torch.zeros(1)
    else:state['contract']['version']='retired_v1'
    # A valid-looking earlier client's private value must not be applied before
    # discovering corruption in the later client's optimizer.
    if damage!='private' and engine.private_names:
        next(iter(state['private'][0].values())).add_(3.)
    before=cpu_copy(engine.params);private=cpu_copy(engine.private)
    with pytest.raises(ValueError):engine.load_state_dict(state)
    for name,value in before.items():assert torch.equal(value,engine.params[name])
    for c in private:
        for name,value in private[c].items():assert torch.equal(value,engine.private[c][name])


@pytest.mark.parametrize('method',METHODS)
def test_v2_selection_uses_role_and_preserves_strict_small_improvements(tmp_path,method):
    Image.new('RGB',(7,5)).save(tmp_path/'image.png')
    args,model_type,_,rows,run=setup(tmp_path/method,method,data_root=tmp_path)
    sources={0:{s:rows(2) for s in ('train','validation','test')}}
    calls=[]
    def score(value):return {k:{'accuracy':value,'count':2} for k in ('All','Open','Closed')}
    def evaluate(engine,sources,args,split,completed,checkpoint,root):
        assert not engine.seen and engine._active_client is None
        calls.append((split,completed))
        x={1:.5,2:.5005,3:.5005}[completed]
        g={1:.9,2:.1,3:.1}[completed] if method in PERSONAL else x
        return {'G':score(g),'P':score(x),'clients':{'G':{0:score(g)},'P':{0:score(x)}}}
    with patch('main_vlm.evaluate_visible',side_effect=evaluate):
        result=run(args,(sources,rows(1),{}),{'synthetic':True},model_type)
    assert result['selection_metric']==('P_val' if method in PERSONAL else 'G_val')
    assert result['best_round']==2 and result['stopped_round']==3
    assert calls==[('validation',1),('validation',2),('validation',3),('test',2)]
    last=torch.load(args.output/'last.pth',weights_only=False)
    assert last['selection']==dict(best=.5005,stop_ref=.5,bad=2,best_round=2)
    prediction=json.loads((args.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert prediction['round']==2 and prediction['checkpoint']=='best.pth'


@pytest.mark.parametrize('method',METHODS)
def test_interrupted_local_update_cannot_be_saved_and_full_boundary_can_restore(tmp_path,method):
    args,model_type,engine_type,rows,_=setup(tmp_path,method)
    configure_precision(args.seed);engine=engine_type(args,model_type(args),{0:2})
    saved=cpu_copy(engine.state_dict())
    def broken():
        yield rows(1)
        raise RuntimeError('interrupted local epoch')
    with pytest.raises(RuntimeError,match='interrupted'):engine.train_client(0,broken(),0)
    with pytest.raises(ValueError):engine.state_dict()
    with pytest.raises(ValueError):engine.aggregate()
    engine.load_state_dict(saved)
    engine.train_client(0,[[r] for r in rows(2)],0);engine.aggregate()
    assert engine.completed_rounds==1


def test_prompt_frozen_projector_and_balanced_policy_are_rejected():
    args=prompt_args(['--alg','promptfl_vlm'])
    assert args.prompt_projector=='trainable' and args.lr==1e-4 and args.projector_lr==2e-5
    with pytest.raises(SystemExit):prompt_args(['--prompt_projector','frozen'])
    for parser in (prompt_args,lora_args):
        with pytest.raises(ValueError):parser(['--selection_policy','balanced'])


def test_two_family_queues_cover_144_lr_trials_and_scale_both_parameter_groups():
    from util.vlm.queue import jobs
    from util.vlm.queue import parse_lora_queue as lora_queue
    from util.vlm.queue import parse_prompt_queue as prompt_queue
    total=0
    for queue,parse in ((lora_queue,lora_args),(prompt_queue,prompt_args)):
        plan=list(jobs(queue([])))
        assert len(plan)==24
        for _,trials in plan:
            total+=len(trials)
            for trial in trials:
                args=parse(trial['options']);factor=trial['lr_multiplier']
                assert args.lr==factor*1e-4 and args.projector_lr==factor*2e-5
                assert args.selection_policy=='objective'
    assert total==144
