"""Two backbone entries: full method coverage, current recipes, isolation and failure propagation."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from tools.vlm.run_vlm_benchmark import METHODS,GROUPS,parse_args,make_plan,family_queues,backbone_lock,main
from util.vlm.protocol import ROOT,BACKBONES


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith('VLM_'):monkeypatch.delenv(name)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','2')


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
def test_real_shell_all_means_13_methods_four_folds_and_156_lr_candidates(tmp_path,backbone):
    result=subprocess.run(['bash',str(ROOT/f'run_{backbone}_benchmark.sh'),'2','all','all','--plan_only',
        '--output_root',str(tmp_path/'output with spaces')],cwd=tmp_path,
        env=dict(os.environ,VLM_PYTHON=sys.executable),capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stderr
    plan=[json.loads(line) for line in result.stdout.splitlines()]
    assert len(plan)==52 and sum(t['trial_count'] for t in plan)==156
    assert {(t['method'],t['fold']) for t in plan}=={(m,f) for m in METHODS for f in range(4)}
    assert {t['backbone'] for t in plan}=={backbone}
    assert not (tmp_path/'output with spaces').exists()
    for t in plan:
        for trial in t['trials']:
            command=trial['command']
            assert command[command.index('--backbone')+1]==backbone and '--resume' in command
            assert command[-1]=='--defer_test'  # Test/U wait until visible-validation LR selection.
            path=command[command.index('--model_path')+1]
            assert path.endswith(BACKBONES[backbone]['model'].split('/')[-1])
            personal=t['method'] in ('fedsalora_vlm','fedpgp_vlm','ditto_vlm','fedspu_vlm')
            assert trial['selection_metric']==('P_val' if personal else 'G_val')


@pytest.mark.parametrize('group',GROUPS)
def test_family_and_single_fold_route_current_recipes_without_changing_budget(group):
    args=parse_args(['llava_med','2',group,'3','--plan_only'])
    plan=make_plan(args)
    assert [t['method'] for t in plan]==list(GROUPS[group])
    assert all(t['fold']==3 and t['trial_count']==3 for t in plan)
    for family,queue,training,protocol in family_queues(args):
        for task in (t for t in plan if t['family']==family):
            for trial in task['trials']:
                parsed=training.parse_args(trial['options'])
                reference=2e-5 if family=='selective' or parsed.alg=='fedavg_vlm' else 5e-5 if family=='adapter' else 1e-4
                assert parsed.lr==reference*trial['lr_multiplier']
                assert parsed.projector_lr==2e-5*trial['lr_multiplier']
                assert parsed.micro_batch==2 and parsed.accumulation==64 and parsed.rounds==200
                assert parsed.min_train_rounds==50 and parsed.patience==40
                assert parsed.selection_policy=='objective'
                assert all((ROOT/name).is_file() for name in protocol.SOURCE_FILES)


@pytest.mark.parametrize('method',METHODS)
def test_each_method_has_an_independent_entry_and_single_lr_ablation(method):
    plan=make_plan(parse_args(['llava_next','1',method,'0','--single_lr','--plan_only']))
    assert len(plan)==1 and plan[0]['trial_count']==1
    assert plan[0]['method']==method and plan[0]['trials'][0]['lr_multiplier']==1.


def test_environment_paths_seed_and_method_overrides_are_forwarded(monkeypatch,tmp_path):
    for key,value in {'VLM_SAVE_DIR':str(tmp_path/'result space'),'VLM_ASSETS':str(tmp_path/'assets space'),
        'VLM_DATA_ROOT':str(tmp_path/'data space'),'VLM_SPLIT_DIR':str(tmp_path/'split space'),
        'VLM_SEED':'11','VLM_DITTO_LAMBDA':'.25','VLM_GA_STEP_SIZE':'.15',
        'VLM_SPU_TARGET_FRACTION':'.125','VLM_SEL_BALANCE':'7','VLM_PLAN_ONLY':'1'}.items():monkeypatch.setenv(key,value)
    args=parse_args(['llava_med'])
    assert args.gpu=='2' and args.plan_only and args.method=='all'
    for family,queue,training,protocol in family_queues(args):
        assert queue.seed==11 and queue.data_root==args.data_root and queue.split_dir==args.split_dir
        assert queue.root==args.output_root/protocol.VERSION and queue.assets==args.assets
        if family=='adapter':assert queue.ditto_lambda==.25 and queue.ga_step_size==.15
        if family=='selective':assert queue.spu_target_fraction==.125 and queue.sel_balance==7
    assert not parse_args(['llava_med','--execute']).plan_only


@pytest.mark.parametrize('options',[
    ['0,1'],['-1'],['GPU'],['0','unknown'],['0','all','4'],['0','all','all','--backbone','llava_next'],
    ['0','all','all','--backbones=llava_next'],['0','all','all','--lr_multipliers','0'],
    ['0','all','all','--lr_multipliers','1','1'],['0','adapter','all','--ditto_lambda','nan'],
    ['0','prompt','all','--trip_experts','0'],['0','selective','all','--spu_target_fraction','0'],
])
def test_invalid_selection_fails_before_launching(options):
    with patch('tools.vlm.run_vlm_benchmark.run_queue') as run:
        with pytest.raises((SystemExit,ValueError)):main(['llava_med',*options,'--plan_only'])
        run.assert_not_called()


def test_distinct_backbones_can_lock_concurrently_but_same_backbone_cannot(tmp_path):
    med=parse_args(['llava_med','0','--output_root',str(tmp_path)])
    nxt=copy.copy(med);nxt.backbone='llava_next'
    with backbone_lock(med),backbone_lock(nxt):
        with pytest.raises(BlockingIOError):
            with backbone_lock(med):pass


def test_execution_dispatches_four_families_and_stops_on_failure(tmp_path):
    calls=[]
    def run(queue,**kw):
        calls.append((list(queue.methods),queue.backbones,kw['training_parser'].__module__))
    with patch('tools.vlm.run_vlm_benchmark.run_queue',side_effect=run):
        main(['llava_med','0','all','0','--output_root',str(tmp_path)])
    assert len(calls)==4 and [m for methods,_,_ in calls for m in methods]==list(METHODS)
    assert all(backbones==['llava_med'] for _,backbones,_ in calls)
    with patch('tools.vlm.run_vlm_benchmark.run_queue',side_effect=RuntimeError('failed')) as run:
        with pytest.raises(RuntimeError,match='failed'):main(['llava_next','1','all','0','--output_root',str(tmp_path)])
        assert run.call_count==1


def test_retired_entries_deleted_and_reporting_helpers_still_import():
    for name in ('benchmark','full_lora_benchmark','lora_benchmark','prompt_benchmark','adapter_benchmark','selective_benchmark'):
        assert not (ROOT/f'run_vlm_{name}.sh').exists()
    for name in ('unified','lora','prompt','adapter','selective','suite'):
        assert not (ROOT/f'tools/run_vlm_{name}.py').exists()
    from util.vlm.legacy_reporting import summarize_method,sample_gpu
    assert callable(summarize_method) and callable(sample_gpu)
