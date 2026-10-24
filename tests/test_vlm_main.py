"""One current training entry: unchanged recipes and actual per-method federation."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from PIL import Image

import main_vlm
from util.vlm.registry import METHODS,family_for,protocol_for,factories_for
from util.vlm.protocol import ROOT


@pytest.mark.parametrize('backbone',['llava_med','llava_next'])
@pytest.mark.parametrize('method',METHODS)
def test_merged_entry_preserves_previous_method_defaults_and_contracts(backbone,method):
    baseline=json.loads((ROOT/'docs/audits/vlm_main_20261024/before_contracts.json').read_text())[f'{backbone}/{method}']
    args=main_vlm.parse_args(['--backbone',backbone,'--alg',method])
    assert protocol_for(method).contract(args)==baseline['contract']
    for field,expected in baseline['defaults'].items():
        actual=getattr(args,field)
        if isinstance(actual,Path):
            previous_root=Path(baseline['defaults']['output']).parents[5]
            assert actual==ROOT/Path(expected).relative_to(previous_root)
        else:assert actual==expected
    assert all((ROOT/name).exists() for name in protocol_for(method).SOURCE_FILES)


def fixtures(method):
    family=family_for(method)
    if family=='full_lora':
        from tests.test_vlm_unified import TinyVLM,samples
        return TinyVLM,samples
    if family=='prompt':
        from tests.test_vlm_unified_prompt import TinyPrompt,records
        return TinyPrompt,records
    if family=='adapter':
        from tests.test_vlm_unified_adapter import TinyAdapter,records
        return TinyAdapter,records
    if method=='fedspu_vlm':
        from tests.test_vlm_fedspu import TinyFedSPU,records
        return TinyFedSPU,records
    from tests.test_vlm_selective_framework import TinySelective,records
    return TinySelective,records


@pytest.mark.parametrize('method',METHODS)
def test_all_methods_execute_real_train_aggregate_validate_save_and_test_through_one_entry(tmp_path,method):
    args=main_vlm.parse_args(['--alg',method,'--device','cpu','--output',str(tmp_path/method),
        '--data_root',str(tmp_path),'--smoke_samples','2','--rounds','2','--micro_batch','1','--accumulation','1'])
    model_type,records=fixtures(method)
    sources={0:{s:records(2) for s in ('train','validation','test')}}
    Image.new('RGB',(8,6)).save(tmp_path/'image.png')
    native,trainer=factories_for(method)
    expected_native={'full_lora':'UnifiedLLaVA','prompt':'PromptLLaVA','adapter':'AdapterLLaVA','selective':'SelectiveLLaVA'}[family_for(method)]
    assert native.__name__==('FedSPULLaVA' if method=='fedspu_vlm' else expected_native)
    captured=[]
    def make_trainer(*parameters):
        engine=trainer(*parameters);captured.append(engine);return engine
    # Inject a small model only; retain the actual selected trainer, common loop,
    # selection/evaluation, state lifecycle and JSONL output for every method.
    with patch('main_vlm.factories_for',return_value=(model_type,make_trainer)) as factory:
        result=main_vlm.run(args,(sources,records(1),{}),{'synthetic':True})
    factory.assert_called_once_with(method)
    assert len(captured)==1 and isinstance(captured[0],trainer)
    assert result['protocol']['method']==method and result['stopped_round']==2
    assert result['selection_metric']==('P_val' if method in ('fedsalora_vlm','fedpgp_vlm','ditto_vlm','fedspu_vlm') else 'G_val')
    best=torch.load(args.output/'best.pth',weights_only=False)
    last=torch.load(args.output/'last.pth',weights_only=False)
    assert best['method']['contract']==protocol_for(method).contract(args)
    assert last['method']['completed_rounds']==2 and last['finished']
    assert 'main_vlm.py' in result['implementation']['files']
    assert not any(name.startswith('main_vlm_') for name in result['implementation']['files'])
    prediction=json.loads((args.output/'predictions/best/U.jsonl').read_text().splitlines()[0])
    assert prediction['round']==result['best_round'] and prediction['checkpoint']=='best.pth'


def test_cli_help_and_current_entry_files(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'main_vlm.py'),'--help'],cwd=tmp_path,
        capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stderr
    assert all(method in result.stdout for method in METHODS)
    assert '--backbone' in result.stdout and 'llava_next' in result.stdout
    assert {p.name for p in ROOT.glob('main_vlm*.py')}=={'main_vlm.py'}


def test_current_entry_rejects_obsolete_legacy_options_and_unknown_algorithms():
    for options in (['--iters','200'],['--model_name','legacy'],['--alg','subflot_vlm']):
        with pytest.raises(SystemExit):main_vlm.parse_args(options)


def test_data_preflight_does_not_resolve_model_or_load_assets(tmp_path):
    args=main_vlm.parse_args(['--alg','trip_vlm','--data_only','--output',str(tmp_path/'output')])
    sources={0:{s:[] for s in ('train','validation','test')}}
    with patch('main_vlm.asset_identity') as assets,patch('main_vlm.factories_for') as factories:
        main_vlm.run(args,(sources,[],{}))
    assets.assert_not_called();factories.assert_not_called()
    assert not args.output.exists()


def test_trip_asset_identity_preserves_scipy_version(tmp_path):
    args=main_vlm.parse_args(['--alg','trip_vlm','--validate_only','--output',str(tmp_path/'output')])
    with patch('main_vlm.asset_identity',return_value={'packages':{}}),patch('main_vlm.factories_for') as factories:
        identity=main_vlm.run(args,({},[],{}))
    assert identity['model']['packages']['scipy']
    factories.assert_not_called()
