#!/usr/bin/env python3
"""Shared dispatcher for the two fixed-backbone VLM experiment shell entries."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from util.vlm.protocol import ROOT,BACKBONES
from util.vlm.queue import (parse_args as parse_full_queue,parse_lora_queue,parse_prompt_queue,
    parse_adapter_queue,parse_selective_queue,jobs,run_queue)

from util.vlm.registry import FAMILIES,METHODS,GROUPS,protocol_for

PROMPT_FIELDS=('prompt_projector','fedpgp_rank','fedpgp_mu','fedpgp_temperature','fedpha_ratio','fedpha_alpha','kgcoop_weight','trip_experts',
    'trip_capacity_train','trip_capacity_infer','trip_cluster_iters','trip_cache_size',
    'trip_cpu_threads','trip_anchor','prompt_loss_chunk_tokens')


def parse_args(argv=None):
    from main_vlm import add_prompt_arguments,add_adapter_arguments,add_selective_arguments
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('backbone',choices=BACKBONES,help='Fixed by the shell entry')
    p.add_argument('gpu',nargs='?',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    p.add_argument('method',nargs='?',choices=(*GROUPS,*METHODS),default='all')
    p.add_argument('fold',nargs='?',choices=('all','0','1','2','3'),default=os.environ.get('VLM_UNSEEN_CLIENT','all'))
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--seed',type=int,default=int(os.environ.get('VLM_SEED','0')))
    p.add_argument('--output_root','--root',type=Path,default=Path(os.environ.get('VLM_SAVE_DIR',str(ROOT/'result/VLM'))))
    p.add_argument('--assets',type=Path,default=Path(os.environ.get('VLM_ASSETS',str(ROOT/'checkpoints/VLM'))))
    p.add_argument('--data_root',type=Path,default=Path(os.environ.get('VLM_DATA_ROOT',str(ROOT/'dataset/VLM'))))
    p.add_argument('--split_dir',type=Path,default=Path(os.environ['VLM_SPLIT_DIR']) if os.environ.get('VLM_SPLIT_DIR') else None)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plan_only',action='store_true',default=os.environ.get('VLM_PLAN_ONLY')=='1')
    mode.add_argument('--execute',dest='plan_only',action='store_false')
    rates=p.add_mutually_exclusive_group()
    rates.add_argument('--single_lr',action='store_true',help='Use the default single reference learning rate')
    rates.add_argument('--lr_multipliers',nargs='+',type=float,default=[1.],
        help='Default: 1.0 only; multiple explicit values opt into learning-rate search')
    p.add_argument('--smoke_samples',type=int,default=0)
    p.add_argument('--smoke_rounds',type=int,default=2)
    add_prompt_arguments(p);add_adapter_arguments(p);add_selective_arguments(p)
    p.set_defaults(ditto_lambda=float(os.environ.get('VLM_DITTO_LAMBDA','1')),
        ga_step_size=float(os.environ.get('VLM_GA_STEP_SIZE','.2')),
        spu_target_fraction=float(os.environ.get('VLM_SPU_TARGET_FRACTION',str(2/32))),
        sel_balance=float(os.environ.get('VLM_SEL_BALANCE','5')))
    p.description=__doc__
    args=p.parse_args(argv)
    if not args.gpu.isdigit():p.error('Specify one physical GPU ID; clients run serially on that GPU')
    if args.fold not in ('all','0','1','2','3'):p.error('Fold must be all or 0..3')
    if os.environ.get('VLM_RECIPE','unified')!='unified':p.error('These entries run the current unified protocol only')
    if args.smoke_samples<0 or args.smoke_samples and not 1<=args.smoke_rounds<=200:p.error('Invalid smoke budget')
    for field in ('output_root','assets','data_root','split_dir'):
        value=getattr(args,field)
        if value is not None:setattr(args,field,value.expanduser().resolve())
    return args


def family_spec(family):
    """All families share one training entry; keep their declared recipes."""
    import main_vlm as training
    parser={'full_lora':parse_full_queue,'prompt':parse_prompt_queue,
            'adapter':parse_adapter_queue,'selective':parse_selective_queue}[family]
    return parser,training,protocol_for(FAMILIES[family][0])


def family_queues(args):
    selected=GROUPS.get(args.method,(args.method,))
    for family,methods in FAMILIES.items():
        chosen=[method for method in methods if method in selected]
        if not chosen:continue
        parser,training,protocol=family_spec(family)
        options=['--python',args.python,'--backbones',args.backbone,'--methods',*chosen,
            '--gpu',args.gpu,'--folds',*(map(str,range(4)) if args.fold=='all' else [args.fold]),
            '--seed',str(args.seed),'--root',str(args.output_root/protocol.VERSION),
            '--assets',str(args.assets),'--data_root',str(args.data_root),
            '--lr_multipliers',*map(str,[1.] if args.single_lr else args.lr_multipliers)]
        if args.split_dir:options+=['--split_dir',str(args.split_dir)]
        if args.smoke_samples:options+=['--smoke_samples',str(args.smoke_samples),'--smoke_rounds',str(args.smoke_rounds)]
        if not args.plan_only:options+=['--execute']
        fields={'full_lora':(),'prompt':PROMPT_FIELDS,'adapter':('ditto_lambda','ga_step_size','blend_gamma','blend_lambda','blend_loss_chunk_tokens',
                'mmapp_train_scale','mmapp_test_scale','mmapp_weight','mmapp_loss_chunk_tokens'),
                'selective':('spu_target_fraction','sel_balance')}[family]
        options += [token for field in fields for token in ('--'+field,str(getattr(args,field)))]
        yield family,parser(options),training,protocol


def make_plan(args):
    result=[]
    for family,queue,training,protocol in family_queues(args):
        for directory,trials in jobs(queue):
            for trial in trials:
                parsed=training.parse_args(trial['options'])
                recipe=protocol.contract(parsed)
                trial['selection_metric']=recipe['selection_metric']
                trial['command']=[queue.python,'-u',str(ROOT/Path(training.__file__).name),*trial['options'],'--defer_test']
            first=training.parse_args(trials[0]['options'])
            result.append({'backbone':args.backbone,'family':family,'method':first.alg,'fold':first.unseen,
                'protocol':protocol.VERSION,'gpu':args.gpu,'output':str(directory),
                'trial_count':len(trials),'trials':trials})
    return result


@contextmanager
def backbone_lock(args):
    directory=args.output_root/'_queues';directory.mkdir(parents=True,exist_ok=True)
    with (directory/f'{args.backbone}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def main(argv=None):
    args=parse_args(argv);plan=make_plan(args)  # Validate every selected recipe before starting anything.
    if args.plan_only:
        for task in plan:print(json.dumps(task,ensure_ascii=False))
        return
    with backbone_lock(args):
        for family,queue,training,protocol in family_queues(args):
            run_queue(queue,training_parser=training.parse_args,contract_factory=protocol.contract,
                      implementation_files=protocol.SOURCE_FILES)


if __name__=='__main__':main()
