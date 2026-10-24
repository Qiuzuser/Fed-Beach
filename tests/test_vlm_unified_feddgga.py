"""GA source oracle, aggregation timing, validation isolation and exact resume."""
import copy
import hashlib
import importlib.util
import json
from unittest.mock import patch

import pytest
import torch
from PIL import Image

from alg.VLM.feddgga_adapter import FedDGGAAdapter
from main_vlm import parse_args, run
from tests.test_vlm_unified_adapter import TinyAdapter, args_for, records
from util.common.generalization_adjustment import adjust_ga_weights, ga_step
from util.vlm.adapter_protocol import METHODS, GA_REFERENCE, contract
from util.vlm.metrics import evaluate
from util.vlm.protocol import ROOT, configure_precision, cpu_copy


def engine_for(path, counts=None, **options):
    args = args_for(path, alg='feddgga_vlm', micro_batch=1, accumulation=1, **options)
    configure_precision(args.seed)
    return FedDGGAAdapter(args, TinyAdapter(args), counts or {0:2, 1:3, 2:4})


def score(value, count=5):
    return {'All': {'accuracy':value, 'count':count}}


def local_round(engine, round_idx):
    states = {}
    for c, n in engine.counts.items():
        engine.train_client(c, [[r] for r in records(n)], round_idx)
        states[c] = cpu_copy(engine.params)
        engine.observe_client_validation(c, score((c+1)/5), .01)
    return states


def test_matches_released_accuracy_branch_and_preserves_zero_gap():
    source = ROOT/'archive/reference/VLM/code/Adapter/FedDG-GA'/GA_REFERENCE['source_file']
    if not source.exists():pytest.skip('The requested FedDG-GA reference checkout is required')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == GA_REFERENCE['source_sha256']
    spec = importlib.util.spec_from_file_location('vlm_ga_source_oracle', source)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    before = {c: .6 for c in range(3)}
    weights = {c:1/3 for c in range(3)}
    # Equal nonzero gaps also differ from a mean-centered implementation.
    for after, step in [({0:.1,1:.7,2:.9},.201), ({0:.8,1:.8,2:.8},.2), ({0:.1,1:.7,2:.9},4.)]:
        expected = module.refine_weight_dict_by_GA(dict(weights),
            {c:{'acc':before[c]} for c in before}, {c:{'acc':after[c]} for c in after}, step, 'acc')
        assert adjust_ga_weights(weights,before,after,step) == expected
        weights = expected
    assert adjust_ga_weights(weights,before,before,.2) == weights
    assert adjust_ga_weights(weights,before,{c:1. for c in before},100.) == weights
    assert ga_step(.2,0,200) == .201 and ga_step(.2,199,200) == pytest.approx(.002)


@pytest.mark.parametrize('optimizer_device',['cpu','model'])
def test_dynamic_weights_apply_to_all_parameters_for_next_round_only(tmp_path,optimizer_device):
    engine = engine_for(tmp_path,optimizer_device=optimizer_device)
    frozen = {n:cpu_copy(p) for n,p in engine.model.named_parameters() if not p.requires_grad}
    for t in range(2):
        used = dict(engine.ga_weights)
        local = local_round(engine,t)
        engine.aggregate()
        expected = {n:sum(local[c][n]*used[c] for c in local) for n in engine.params}
        for n,p in expected.items():torch.testing.assert_close(engine.global_state[n],p,atol=1e-7,rtol=1e-6)
        with pytest.raises(ValueError,match='GA checkpoint'):engine.state_dict()
        with pytest.raises(ValueError,match='feedback'):engine.train_client(0,[],t+1)
        snapshot = cpu_copy(engine.global_state)
        engine.adjust_aggregation_weights(t,{0:score(.8),1:score(.3),2:score(.2)})
        assert engine.ga_weights[2] > engine.ga_weights[1] > engine.ga_weights[0]
        for n,p in snapshot.items():assert torch.equal(engine.global_state[n],p)
        assert engine.ga_history[-1]['weights_used'] == used
        for c in engine.counts:
            engine.personal_model(c)
            for n,p in engine.params.items():assert torch.equal(p.cpu(),snapshot[n])
        with pytest.raises(ValueError,match='exactly once'):
            engine.adjust_aggregation_weights(t,{0:score(.8),1:score(.3),2:score(.2)})
    for n,p in engine.model.named_parameters():
        if n in frozen:assert p.grad is None and torch.equal(p,frozen[n])
    for c,state in engine.optimizers.items():
        for moment in state['state'].values():
            assert moment['exp_avg'].dtype == moment['exp_avg_sq'].dtype == torch.float32
            assert int(moment['step']) == engine.steps[c]
    info = engine.efficiency()
    payload = sum(p.numel()*4 for p in engine.params.values())
    assert info['communication_bytes'] == 2*3*2*payload + 2*3*16
    assert info['ga_feedback']['additional_local_validation_QA'] == {0:10,1:10,2:10}
    assert info['private_parameters_per_client'] == 0


def test_feedback_phase_guards_and_client_domain_checks(tmp_path):
    engine = engine_for(tmp_path)
    engine.train_client(0,[[r] for r in records(2)],0)
    with pytest.raises(ValueError):engine.aggregate()
    with pytest.raises(ValueError):engine.train_client(1,[],0)
    with pytest.raises(ValueError):engine.local_model(1)
    with pytest.raises(ValueError):engine.observe_client_validation(0,score(float('nan')),0.)
    engine.observe_client_validation(0,score(.5),0.)
    with pytest.raises(ValueError):engine.observe_client_validation(0,score(.5),0.)
    for c in (1,2):
        engine.train_client(c,[[r] for r in records(engine.counts[c])],0)
        engine.observe_client_validation(c,score(.5),0.)
    engine.aggregate()
    with pytest.raises(ValueError):engine.adjust_aggregation_weights(0,{1:score(.5),2:score(.5),3:score(.5)})
    with pytest.raises(ValueError):engine.adjust_aggregation_weights(0,{0:score(.5,4),1:score(.5),2:score(.5)})


class FeedbackAdapter(TinyAdapter):
    feedback_client = None
    def generate_one(self,row):
        result = super().generate_one(row)
        if self.feedback_client is not None and int(row['id']) >= self.feedback_client:
            result['raw_output'] = 'no'
        return result


def test_resume_restores_dynamic_weights_and_moments_without_test_feedback(tmp_path):
    Image.new('RGB',(7,5),'white').save(tmp_path/'image.png')
    sources = {c:{s:records(c+2 if s=='train' else 3) for s in ('train','validation','test')} for c in range(3)}
    data = (sources,records(2),{'synthetic':True})
    calls = []
    def measured(model,rows,args,client,path,round_idx,checkpoint,capability):
        calls.append((capability,client))
        if capability=='GA_local_validation':
            assert rows is sources[client]['validation'] and client != args.unseen
            # Simulate an evaluator consuming RNG; training must still resume exactly.
            torch.rand(7)
            model.feedback_client = client
        try:return evaluate(model,rows,args,client,path,round_idx,checkpoint,capability)
        finally:model.feedback_client=None
    args = args_for(tmp_path/'resumed',alg='feddgga_vlm',data_root=tmp_path,unseen=3,defer_test=True)
    with patch('main_vlm.evaluate',side_effect=measured):
        assert run(args,data,{'toy':True},FeedbackAdapter,stop_after=2) is None
        args.resume=True;torch.rand(13)
        run(args,data,{'toy':True},FeedbackAdapter)
        direct = copy.copy(args);direct.output=tmp_path/'direct';direct.resume=False
        run(direct,data,{'toy':True},FeedbackAdapter)
    assert all(cap=='GA_local_validation' and c!=3 for cap,c in calls)
    assert not (args.output/'predictions/best').exists()
    resumed = torch.load(args.output/'last.pth',weights_only=False)['method']
    baseline = torch.load(direct.output/'last.pth',weights_only=False)['method']
    assert resumed['ga']['weights'] == baseline['ga']['weights']
    assert len(set(resumed['ga']['weights'].values())) > 1
    for n,p in resumed['global'].items():assert torch.equal(p,baseline['global'][n])
    for c,opt in resumed['optimizers'].items():
        for k,moment in opt['state'].items():
            for n,v in moment.items():assert torch.equal(v,baseline['optimizers'][c]['state'][k][n])
    args.defer_test=False
    result = run(args,data,{'toy':True},FeedbackAdapter)
    assert result['G']==result['P'] and result['best_round']==1 and result['stopped_round']==4
    assert result['efficiency_at_stop']['ga_feedback']['additional_local_validation_QA']=={0:12,1:12,2:12}
    row=json.loads((args.output/'predictions/round0001/ga_local_validation/client0.jsonl').read_text().splitlines()[0])
    assert row['capability']=='GA_local_validation' and row['method']=='feddgga_vlm'


@pytest.mark.parametrize('damage',['missing','weights','history','clients','cost','gap','step'])
def test_checkpoint_rejects_missing_or_inconsistent_ga_state(tmp_path,damage):
    engine=engine_for(tmp_path);local_round(engine,0);engine.aggregate()
    engine.adjust_aggregation_weights(0,{c:score(.8) for c in engine.counts})
    state=cpu_copy(engine.state_dict())
    if damage=='missing':del state['ga']
    elif damage=='weights':state['ga']['weights'][0]=.99
    elif damage=='history':state['ga']['history'].clear()
    elif damage=='clients':state['ga']['history'][0]['global_validation'][3]=.5
    elif damage=='cost':state['communication']['ga_feedback_upload']=0
    elif damage=='gap':state['ga']['history'][0]['accuracy_gap'][0]=0.
    else:state['ga']['history'][0]['step_size']=.3
    with pytest.raises(ValueError):engine_for(tmp_path).load_state_dict(state)


def test_three_method_queue_and_ga_protocol(tmp_path):
    from util.vlm.queue import parse_adapter_queue as queue_args
    from util.vlm.queue import jobs
    assert METHODS==('fedavgadapter_vlm','ditto_vlm','feddgga_vlm')
    plans=list(jobs(queue_args(['--root',str(tmp_path)])))
    assert len(plans)==24 and sum(len(trials) for _,trials in plans)==72
    for _,trials in plans:
        for trial in trials:
            args=parse_args(trial['options'])
            assert args.ga_step_size==.2
            if args.alg=='feddgga_vlm':
                recipe=contract(args)
                assert recipe['selection_metric']=='G_val'
                assert recipe['ga']['base_step_size']==.2 and recipe['evaluation_models'].endswith('P=G')
    for value in ('nan','inf','-0.1'):
        with pytest.raises(ValueError):parse_args(['--alg','feddgga_vlm','--ga_step_size',value])
