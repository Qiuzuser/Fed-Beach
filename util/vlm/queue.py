#!/usr/bin/env python3
"""Internal VLM queue engine; the public entries are the two backbone shell scripts."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from util.vlm.protocol import ROOT, VERSION, METHODS, BACKBONES, SOURCE_FILES, sha256, digest, json_write, contract
from main_vlm import parse_args as training_args
from util.vlm.optimization import REFERENCE_LR
from util.vlm.registry import reference_lr


def select_trial(trials):
    """Stable ties favor the earlier configured LR candidate; no test/U fields used."""
    return max(range(len(trials)),key=lambda i:trials[i]['training']['best_validation'])


def parse_args(argv=None, *, methods=METHODS, protocol_version=VERSION, parser_hook=None, default_methods=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--backbones',nargs='+',choices=BACKBONES,default=list(BACKBONES))
    p.add_argument('--methods',nargs='+',choices=methods,default=list(methods if default_methods is None else default_methods))
    p.add_argument('--folds',type=int,nargs='+',choices=range(4),default=list(range(4)))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--gpu',default='0',help='One GPU, with serial clients; physical GPU index')
    p.add_argument('--root',type=Path,default=ROOT/'result/VLM'/protocol_version)
    p.add_argument('--assets',type=Path,default=ROOT/'checkpoints/VLM')
    p.add_argument('--data_root',type=Path,default=ROOT/'dataset/VLM')
    p.add_argument('--split_dir',type=Path)
    p.add_argument('--selection_policy',choices=('balanced','objective'),default='objective',
        help='Current framework selects G_val for G/U methods and P_val for personalized methods')
    p.add_argument('--lr_multipliers',type=float,nargs='+',default=[1.],
        help='Default: one reference learning rate; search requires explicit multipliers')
    p.add_argument('--execute',action='store_true',help='Without this flag print the plan only')
    p.add_argument('--smoke_samples',type=int,default=0)
    p.add_argument('--smoke_rounds',type=int,default=2)
    if parser_hook is not None:parser_hook(p)
    args=p.parse_args(argv)
    if ',' in args.gpu:p.error('This runner uses one GPU with serial clients; pass one physical GPU ID')
    if any(v<=0 or not __import__('math').isfinite(v) for v in args.lr_multipliers):p.error('LR multipliers must be finite and positive')
    if len(set(args.lr_multipliers))!=len(args.lr_multipliers):p.error('Duplicate LR multipliers')
    if args.selection_policy!='objective':p.error('Current VLM queues require objective selection')
    return args


def jobs(args):
    for backbone in args.backbones:
        for method in args.methods:
            for fold in args.folds:
                directory=args.root/backbone/method/f'unseen{fold}_seed{args.seed}'
                trials=[]
                for factor in args.lr_multipliers:
                    output=directory/f'lr{factor:g}'
                    options=['--backbone',backbone,'--alg',method,'--unseen',str(fold),'--seed',str(args.seed),
                        '--lr',str(factor*getattr(args,'reference_lr',reference_lr(method))),
                        '--projector_lr',str(factor*REFERENCE_LR),'--output',str(output),'--data_root',str(args.data_root),
                        '--model_path',str(args.assets/BACKBONES[backbone]['model'].split('/')[-1]),
                        '--vision_path',str(args.assets/'clip-vit-large-patch14-336'),
                        '--source_path',str(args.assets/'sources'/BACKBONES[backbone]['source_dir']),
                        '--selection_policy',args.selection_policy,'--resume']
                    if args.split_dir:options+=['--split_dir',str(args.split_dir)]
                    if args.smoke_samples:options+=['--smoke_samples',str(args.smoke_samples),'--rounds',str(args.smoke_rounds)]
                    options+=getattr(args,'extra_train_options',[])
                    trials.append({'lr_multiplier':factor,'output':str(output),'options':options})
                yield directory,trials


def launch(args,options,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    command=[args.python,'-u',str(getattr(args,'entrypoint',ROOT/'main_vlm.py')),*options]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,TOKENIZERS_PARALLELISM='false')
    print(shlex.join(command),flush=True)
    with log.open('a') as stream:
        subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def run_queue(args, *, training_parser=training_args, contract_factory=contract, implementation_files=SOURCE_FILES):
    if not args.execute:
        for directory,trials in jobs(args):
            for trial in trials:print(shlex.join([args.python,str(getattr(args,'entrypoint',ROOT/'main_vlm.py')),*trial['options'],'--defer_test']))
        return
    args.root.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for backbone in sorted(set(args.backbones)):
            folder=args.root/backbone;folder.mkdir(parents=True,exist_ok=True)
            lock=stack.enter_context((folder/'queue.lock').open('w'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source_hashes={f:sha256(ROOT/f) for f in implementation_files}
        provenance=args.root/'source'/digest(source_hashes)
        for filename in implementation_files:
            destination=provenance/filename;destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes((ROOT/filename).read_bytes())
        for directory,trials in jobs(args):
            if source_hashes!={f:sha256(ROOT/f) for f in implementation_files}:
                raise RuntimeError('Implementation changed while queue was running')
            identities=[]
            for trial in trials:
                output=Path(trial['output']);training=output/'training.json'
                expected=contract_factory(training_parser(trial['options']))
                if training.exists():
                    identity=json.loads((output/'identity.json').read_text())
                    if identity['protocol']!=expected or identity['implementation']['files']!=source_hashes:
                        raise ValueError(f'Existing trial uses a different recipe/code: {output}')
                else:launch(args,[*trial['options'],'--defer_test'],output/'train.log')
                trial['training']=json.loads(training.read_text())
                identity=json.loads((output/'identity.json').read_text())
                if digest(identity)!=trial['training']['fingerprint']:raise ValueError('Trial identity changed')
                identities.append({k:identity[k] for k in ('data','model','implementation')})
            if any(value!=identities[0] for value in identities):raise ValueError('LR trials differ in data, model or code')
            chosen=select_trial(trials);selected=trials[chosen]
            json_write(directory/'selection.json',{'selection_policy':args.selection_policy,
                'selected_lr_multiplier':selected['lr_multiplier'],'selected_trial':selected['output'],
                'selected_validation':selected['training']['best_validation'],
                'tie_rule':'earliest configured candidate','trials':trials,
                'search_communication_bytes':sum(t['training']['efficiency_at_stop']['communication_bytes'] for t in trials),
                'search_rounds':sum(t['training']['stopped_round'] for t in trials),
                'search_client_seconds':sum(sum(t['training']['efficiency_at_stop']['client_seconds'].values()) for t in trials),
                'search_additional_validation_QA':sum(sum(t['training']['efficiency_at_stop'].get('ga_feedback',{}).get(
                    'additional_local_validation_QA',{}).values()) for t in trials),
                'search_additional_validation_seconds':sum(sum(t['training']['efficiency_at_stop'].get('ga_feedback',{}).get(
                    'additional_local_validation_seconds',{}).values()) for t in trials)})
            final=Path(selected['output'])/'result.json'
            if not final.exists():launch(args,selected['options'],Path(selected['output'])/'evaluate.log')
            elif json.loads(final.read_text())['fingerprint']!=selected['training']['fingerprint']:
                raise ValueError('Selected test results belong to another run')
        # Two backbone queues can train concurrently; serialize their shared summary writes.
        with (args.root/'summary.lock').open('w') as summary_lock:
            fcntl.flock(summary_lock,fcntl.LOCK_EX)
            subprocess.run([args.python,str(ROOT/'tools/vlm/summarize_vlm_unified.py'),'--root',str(args.root)],check=True)



def parse_lora_queue(argv=None):
    return parse_args(argv,methods=('fedavglora_vlm','fedsalora_vlm','fedpego_vlm'),protocol_version=VERSION)



def parse_prompt_queue(argv=None):
    from main_vlm import add_prompt_arguments
    from util.vlm.prompt_protocol import METHODS,VERSION,REFERENCE_LR
    args=parse_args(argv,methods=METHODS,protocol_version=VERSION,parser_hook=add_prompt_arguments)
    args.entrypoint=ROOT/'main_vlm.py'
    args.reference_lr=REFERENCE_LR
    fields=('prompt_projector','fedpgp_rank','fedpgp_mu','fedpgp_temperature','fedpha_ratio','fedpha_alpha','kgcoop_weight','trip_experts',
            'trip_capacity_train','trip_capacity_infer','trip_cluster_iters','trip_cache_size',
            'trip_cpu_threads','trip_anchor','prompt_loss_chunk_tokens')
    args.extra_train_options=[token for field in fields for token in ('--'+field,str(getattr(args,field)))]
    return args



def parse_adapter_queue(argv=None):
    import math
    from main_vlm import add_adapter_arguments
    from util.vlm.adapter_protocol import METHODS,SUPPORTED_METHODS,VERSION,REFERENCE_LR
    args = parse_args(argv, methods=SUPPORTED_METHODS, default_methods=METHODS,
                      protocol_version=VERSION, parser_hook=add_adapter_arguments)
    if args.selection_policy != 'objective':
        raise ValueError('VLM Adapter requires objective selection: G/U methods use G_val; BLEND/Ditto use P_val')
    args.entrypoint = ROOT/'main_vlm.py'
    args.reference_lr = REFERENCE_LR
    if not math.isfinite(args.ditto_lambda) or args.ditto_lambda < 0:
        raise ValueError('ditto_lambda must be finite and nonnegative')
    if not math.isfinite(args.ga_step_size) or args.ga_step_size < 0:
        raise ValueError('ga_step_size must be finite and nonnegative')
    fields=('ditto_lambda','ga_step_size','blend_gamma','blend_lambda','blend_loss_chunk_tokens',
            'mmapp_train_scale','mmapp_test_scale','mmapp_weight','mmapp_loss_chunk_tokens')
    args.extra_train_options=[token for field in fields for token in ('--'+field,str(getattr(args,field)))]
    return args



def parse_selective_queue(argv=None):
    import math
    from main_vlm import add_selective_arguments
    from util.vlm.selective_protocol import METHODS,SUPPORTED_METHODS,VERSION,REFERENCE_LR
    args=parse_args(argv,methods=SUPPORTED_METHODS,default_methods=METHODS,
                    protocol_version=VERSION,parser_hook=add_selective_arguments)
    if args.selection_policy!='objective':raise ValueError('Last2/SPIDER/legacy Layer FT select G_val; FedSPU selects P_val')
    if not math.isfinite(args.spu_target_fraction) or not 0<args.spu_target_fraction<=1:
        raise ValueError('spu_target_fraction must be in (0,1]')
    args.entrypoint=ROOT/'main_vlm.py';args.reference_lr=REFERENCE_LR
    if not math.isfinite(args.sel_balance) or args.sel_balance<0:raise ValueError('Invalid joint-selection penalty')
    args.extra_train_options=['--spu_target_fraction',str(args.spu_target_fraction),'--sel_balance',str(args.sel_balance)]
    return args
