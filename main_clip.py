#!/usr/bin/env python3
"""Unified FP32 ISIC/GDR Full-FT/LoRA/Prompt/Adapter/Selective on both CLIP backbones."""
import argparse
import copy
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault('USE_TF','0')  # This entry point uses PyTorch only.

import numpy as np
import torch

from alg.CLIP.unified import UnifiedFederatedCLIP,build_federated_method
from datautil.clip.clip_unified import load_frame, make_loaders
from network.CLIP.unified import asset_identity
from util.common.benchmark_protocol import update_selection
from util.clip.metrics import validate, test_capabilities, evaluate
from util.clip.protocol import (METHODS, BACKBONES, EVALUATION_METRICS, ROOT, DEFAULT_ASSETS,
    CLASSIFIER_METHODS, PERSISTENT_SELECTIVE_METHODS, SELECTIVE_ADAMW_LR, SELECTIVE_ADAMW_WEIGHT_DECAY, metric_model_dir,
    PROMPT_METHODS, FULL_LORA_METHODS, FULL_FT_LR, LORA_LR, FULL_LORA_WEIGHT_DECAY, FULL_FT_ETA_MIN, LORA_ETA_MIN,
    DEFAULT_PROMPT_METHODS, PROMPT_LR, PROMPT_WEIGHT_DECAY,
    DEFAULT_ADAPTER_METHODS, ADAPTER_LR, ADAPTER_WEIGHT_DECAY, ADAPTER_ETA_MIN,
    ADAPTER_METHODS, CONTRASTIVE_ADAPTER_METHODS, SELECTIVE_METHODS,
    recipe, selection_metric, json_write, sha256_file, source_identity, DATASETS, spec_for)
from util.clip.federated_efficiency import FederatedCosts


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alg',choices=METHODS+('fedlora',),default='fedavglora')
    p.add_argument('--backbone',choices=BACKBONES,default='biomedclip')
    p.add_argument('--dataset',choices=DATASETS,default='isic')
    p.add_argument('--eval_metric',choices=EVALUATION_METRICS,default=None,
                   help='Metric for validation, checkpoint selection, early stopping and final G/P/U/O')
    p.add_argument('--classifier_head', action='store_true',
                   help='Train a shared image Linear head plus native image/class-text CE (1:1); predict with equal probability fusion')
    p.add_argument('--no_classifier_head', dest='classifier_head', action='store_false',
                   help='Explicitly reproduce the historical image/class-text-only experiment')
    p.set_defaults(classifier_head=None)
    p.add_argument('--data_root',type=Path,default=None)
    p.add_argument('--split_dir',type=Path,default=None)
    p.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    p.add_argument('--result_root',type=Path,default=None)
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--unseen',type=int,choices=range(6),default=0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval_batch',type=int,default=32)
    p.add_argument('--local_epochs',type=int,default=1)
    p.add_argument('--rounds',type=int,default=200)
    p.add_argument('--eval_every',type=int,default=1)
    p.add_argument('--checkpoint_every',type=int,default=10)
    p.add_argument('--min_train_rounds',type=int,default=50)
    p.add_argument('--patience',type=int,default=40)
    p.add_argument('--min_delta',type=float,default=.001)
    p.add_argument('--num_workers',type=int,default=4)
    p.add_argument('--lr',type=float,default=None,help='Reference LR before any search multiplier')
    p.add_argument('--weight_decay',type=float,default=None)
    p.add_argument('--eta_min',type=float,default=None)
    p.add_argument('--pego_lambda',type=float,default=1e-3)
    p.add_argument('--adapter_warmup_lr',type=float,default=1e-5,
                   help='Warmup LR for retained FedMedCLIP/GA only; default Adapter methods use no warmup')
    p.add_argument('--mma_start',type=int,default=5,help='pFedMMA first block, one-based inclusive')
    p.add_argument('--mma_end',type=int,default=12,help='pFedMMA last block, one-based inclusive')
    p.add_argument('--mma_dim',type=int,default=32)
    p.add_argument('--mma_scale',type=float,default=.001)
    p.add_argument('--ga_step_size',type=float,default=.2)
    p.add_argument('--spu_neuron_fraction',type=float,default=.5)
    p.add_argument('--last_k',type=int,default=4,
                   help='fedavg_lastk: fixed number of final complete visual blocks (default 4; range 1..12)')
    p.add_argument('--prompt_tokens',type=int,default=16)
    p.add_argument('--prompt_warmup_lr',type=float,default=1e-5,
                   help='Warmup LR for retained FedPGP only; PromptFL/PromptFolio/TRIP-CLIP use no warmup')
    p.add_argument('--prompt_text_chunk',type=int,default=8)
    p.add_argument('--folio_theta',type=float,default=.2,
                   help='PromptFolio private text-feature mixture weight (paper: 0.2)')
    p.add_argument('--pgp_rank',type=int,default=4)
    p.add_argument('--pgp_mu',type=float,default=1.)
    p.add_argument('--pgp_temperature',type=float,default=.5)
    p.add_argument('--trip_experts',type=int,default=4)
    p.add_argument('--trip_alpha',type=float,default=1.)
    p.add_argument('--trip_capacity_train',type=float,default=1.)
    p.add_argument('--trip_capacity_infer',type=float,default=2.)
    p.add_argument('--trip_cluster_iters',type=int,default=100)
    p.add_argument('--search',action='store_true',help='Explicit source-validation LR search (three trials by default)')
    p.add_argument('--lr_multipliers',nargs='+',type=float,default=[1.,.3,3.])
    p.add_argument('--keep_all_trial_checkpoints',action='store_true',
                   help='Keep full losing-trial checkpoints after final model selection; metrics are always retained')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--validate_only',action='store_true')
    p.add_argument('--smoke_samples',type=int,default=0,help='Explicit bounded correctness run; zero uses complete data')
    args=p.parse_args(argv)
    if args.data_root is None:args.data_root=spec_for(args)['data_root']
    if args.alg=='fedlora':args.alg='fedavglora'
    if args.classifier_head is None:args.classifier_head=args.alg in CLASSIFIER_METHODS
    if args.eval_metric is None:
        args.eval_metric='auc' if args.alg in PERSISTENT_SELECTIVE_METHODS else 'acc' if args.classifier_head else 'bacc'
    if args.classifier_head and args.alg not in CLASSIFIER_METHODS:
        p.error('--classifier_head supports Full FT, default LoRA/Prompt/Adapter methods, fedavg_lastk, fedspu and spiderclip')
    if args.classifier_head and args.eval_metric not in ('acc', 'auc'):
        p.error('The unified dual-head experiment supports --eval_metric acc or auc')
    if args.result_root is None:
        args.result_root=(ROOT/('result' if args.dataset=='gdr' else f'result/CLIP_ISIC_{args.eval_metric.upper()}')
                          if args.classifier_head or args.eval_metric=='auc' else
                          ROOT/('result/CLIP_GDR_70_10_20_v2' if args.dataset=='gdr' else 'result/CLIP'))
    prompt=args.alg in PROMPT_METHODS
    adapter=args.alg in ADAPTER_METHODS
    selective=args.alg in SELECTIVE_METHODS
    persistent_selective=args.alg in PERSISTENT_SELECTIVE_METHODS
    full_lora=args.alg in FULL_LORA_METHODS
    full_lora_eta_min=FULL_FT_ETA_MIN if args.alg=='fedavg' else LORA_ETA_MIN
    standard_prompt=args.alg in DEFAULT_PROMPT_METHODS
    standard_adapter=args.alg in DEFAULT_ADAPTER_METHODS
    if args.lr is None:
        args.lr=(FULL_FT_LR if args.alg=='fedavg' else LORA_LR if full_lora else
                 PROMPT_LR if standard_prompt else ADAPTER_LR if standard_adapter else
                 SELECTIVE_ADAMW_LR if persistent_selective else 2e-5 if selective else 1e-4)
    if args.weight_decay is None:
        args.weight_decay=(FULL_LORA_WEIGHT_DECAY if full_lora else PROMPT_WEIGHT_DECAY if standard_prompt else
                           ADAPTER_WEIGHT_DECAY if standard_adapter else SELECTIVE_ADAMW_WEIGHT_DECAY if persistent_selective else
                           .01 if selective else 0.)
    if args.eta_min is None:
        args.eta_min=full_lora_eta_min if full_lora else ADAPTER_ETA_MIN if standard_adapter else 0.
    for key in ('batch','eval_batch','local_epochs','rounds','eval_every','checkpoint_every'):
        if getattr(args,key)<1:p.error(f'--{key} must be positive')
    if args.rounds>200:p.error('Unified maximum training budget is 200 rounds')
    if min(args.min_train_rounds,args.patience,args.num_workers,args.smoke_samples)<0:p.error('Negative integer option')
    if (not math.isfinite(args.lr) or args.lr<=0 or not math.isfinite(args.weight_decay) or args.weight_decay<0
            or not math.isfinite(args.eta_min) or not 0<=args.eta_min<=args.lr
            or not math.isfinite(args.min_delta) or args.min_delta<0
            or not math.isfinite(args.pego_lambda) or args.pego_lambda<0):
        p.error('Invalid optimizer/loss/stopping configuration')
    if full_lora and (args.weight_decay!=FULL_LORA_WEIGHT_DECAY or args.eta_min!=full_lora_eta_min):
        p.error(f'Unified {args.alg} requires AdamW weight_decay=0.1 and cosine eta_min={full_lora_eta_min:g}')
    selective_decay=SELECTIVE_ADAMW_WEIGHT_DECAY if persistent_selective else .01
    if selective and (args.weight_decay!=selective_decay or args.eta_min!=0.):
        p.error(f'Unified {args.alg} requires AdamW weight_decay={selective_decay:g} and cosine eta_min=0')
    if args.alg=='fedavg_lastk' and not 1<=args.last_k<=12:
        p.error('--last_k must be in 1..12')
    if not math.isfinite(args.spu_neuron_fraction) or not 0<args.spu_neuron_fraction<=1:
        p.error('--spu_neuron_fraction must be in (0,1]')
    if prompt:
        expected_decay=PROMPT_WEIGHT_DECAY if standard_prompt else 0.
        if args.weight_decay!=expected_decay:
            p.error(f'Unified {args.alg} requires AdamW weight_decay={expected_decay:g}')
    if adapter:
        expected_decay=ADAPTER_WEIGHT_DECAY if standard_adapter else 0.
        if args.weight_decay!=expected_decay:
            p.error(f'Unified {args.alg} requires AdamW weight_decay={expected_decay:g}')
        if standard_adapter and args.eta_min!=ADAPTER_ETA_MIN:
            p.error('Unified default Adapter methods require cosine eta_min=0')
    if args.alg in CONTRASTIVE_ADAPTER_METHODS and args.batch<2:p.error('Batch contrastive Adapters require batch>=2')
    if (not 1<=args.mma_start<=args.mma_end<=12 or args.mma_dim<1
            or not math.isfinite(args.mma_scale) or args.mma_scale<=0):
        p.error('Invalid pFedMMA block range, bottleneck dimension or residual scale')
    if (not math.isfinite(args.ga_step_size) or args.ga_step_size<0
            or not math.isfinite(args.adapter_warmup_lr) or args.adapter_warmup_lr<=0):
        p.error('Invalid GA step or Adapter warmup learning rate')
    if min(args.prompt_tokens,args.prompt_text_chunk,args.pgp_rank,args.trip_experts,args.trip_cluster_iters)<1:
        p.error('Prompt lengths, ranks, experts and chunk/iteration counts must be positive')
    if any(not math.isfinite(v) or v<0 for v in (args.pgp_mu,args.trip_alpha)):
        p.error('Prompt loss coefficients must be non-negative and finite')
    if not math.isfinite(args.folio_theta) or not 0<=args.folio_theta<=1:
        p.error('--folio_theta must be finite and in [0,1]')
    if (not math.isfinite(args.pgp_temperature) or args.pgp_temperature<=0
            or not math.isfinite(args.prompt_warmup_lr) or args.prompt_warmup_lr<=0
            or any(not math.isfinite(c) or c<1 for c in (args.trip_capacity_train,args.trip_capacity_infer))):
        p.error('Invalid Prompt temperature, warmup LR or routing capacities')
    if len(set(args.lr_multipliers))!=len(args.lr_multipliers) or any(not math.isfinite(m) or m<=0 for m in args.lr_multipliers):
        p.error('LR multipliers must be unique positive finite values')
    if args.search and min(args.lr_multipliers)*args.lr<args.eta_min:p.error('LR search starts below cosine eta_min')
    model_dir=metric_model_dir(args.backbone,args.eval_metric) if args.classifier_head or args.eval_metric=='auc' else args.backbone
    if args.output is None:args.output=args.result_root/model_dir/args.alg/f'unseen{args.unseen}_seed{args.seed}'
    args.reference_lr=args.lr
    return args


def fp32(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')


@contextmanager
def directory_lock(directory, filename='.run.lock'):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/filename).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def atomic_checkpoint(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    torch.save(payload,tmp);tmp.replace(path)


def link_checkpoint(link,target):
    temporary=link.with_name(link.name+'.link_tmp')
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(target,link.parent))
    temporary.replace(link)


def append(path,value):
    with path.open('a') as stream:stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


def trim(path,completed_round):
    if not path.exists():return
    rows=[]
    for line in path.read_text().splitlines():
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if row['round']<=completed_round:rows.append(row)
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))


def rng_state(loaders,device):
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
            'numpy':np.random.get_state(),'python':random.getstate(),
            'loaders':{c:loader.generator.get_state() for c,loader in loaders.items()},
            'dataset_epoch':{c:(getattr(loader.dataset,'round',0),getattr(loader.dataset,'epoch',0)) for c,loader in loaders.items()}}


def restore_rng(state,loaders,device):
    torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])
    if device.type=='cuda' and state['cuda'] is not None:torch.cuda.set_rng_state(state['cuda'],device)
    for c,loader in loaders.items():
        loader.generator.set_state(state['loaders'][c])
        if hasattr(loader.dataset,'set_epoch'):loader.dataset.set_epoch(*state['dataset_epoch'][c])


def identity_for(args,data_identity,model_identity):
    identity={'version':spec_for(args)['version'],'backbone':model_identity,'data':data_identity,'recipe':recipe(args),
              'implementation':source_identity(),
              'seed':args.seed,'unseen':args.unseen,'smoke_samples':args.smoke_samples,'eval_batch':args.eval_batch}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return identity,digest


def guard_identity(directory,identity,digest):
    path=directory/'identity.json'
    if path.exists() and json.loads(path.read_text())['fingerprint']!=digest:
        raise ValueError(f'Output uses another data/model/protocol configuration: {directory}')
    json_write(path,{'fingerprint':digest,**identity})


def run_trial(args,frame,data_identity,model_identity=None,model_factory=None):
    """Train with visible validation only. Test/U are evaluated after trial selection."""
    output=args.output
    with directory_lock(output):
        fp32(args.seed)
        if model_identity is None:model_identity=asset_identity(args.assets,args.backbone)
        identity,digest=identity_for(args,data_identity,model_identity)
        guard_identity(output,identity,digest)
        summary_path=output/'validation_result.json'
        if not args.resume and any((output/name).exists() for name in ('last.pth','best.pth','validation_result.json')):
            raise FileExistsError('Existing experiment state: use --resume or choose a new output directory')
        if args.resume and summary_path.exists():
            summary=json.loads(summary_path.read_text())
            if summary['fingerprint']!=digest:raise ValueError('Trial fingerprint mismatch')
            return summary
        train,val,_,_=make_loaders(frame,args)
        sizes={c:len(loader.dataset) for c,loader in train.items()}
        if model_factory:
            model=model_factory(args)
            method=build_federated_method(args,sizes,model=model,identity=model_identity)
        else:
            method=build_federated_method(args,sizes)
        if getattr(method.model,'lora_summary',None) is not None:
            json_write(output/'lora_layout.json',method.model.lora_summary)
        if getattr(method.model,'mma_summary',None) is not None:
            json_write(output/'mma_layout.json',method.model.mma_summary)
        if getattr(method.model,'adapter_summary',None) is not None:
            json_write(output/'adapter_layout.json',method.model.adapter_summary)
        if getattr(method.model,'classifier_summary',None) is not None:
            json_write(output/'classifier_layout.json',method.model.classifier_summary)
        if getattr(method.model,'lastk_summary',None) is not None:
            json_write(output/'lastk_layout.json',method.model.lastk_summary)
        costs=FederatedCosts(method)
        criterion=selection_metric(args.alg)
        selection={'best_X':None,'stop_ref':None,'bad_evaluations':0,'best':None,'best_path':None,
                   'stopped_round':None,'stopped_early':False}
        start=0;last_best_path=None
        last_path=output/'last.pth';best_alias=output/'best.pth'
        if args.resume:
            candidates=[]
            for p in (last_path,best_alias):
                if p.exists():
                    ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
                    if ck['fingerprint']!=digest:raise ValueError('Checkpoint fingerprint mismatch')
                    candidates.append((ck['round'],p==last_path,ck))
                    if p==last_path:last_best_path=ck['selection']['best_path']
            if candidates:
                _,_,ck=max(candidates,key=lambda x:(x[0],x[1]))
                method.load_state_dict(ck['method']);costs.update_auxiliary_statistics(method)
                costs.load_state_dict(ck['costs'])
                selection=copy.deepcopy(ck['selection']);start=ck['round']
                restore_rng(ck['rng'],train,method.device)
                link_checkpoint(best_alias,output/selection['best_path'])
                print(f'Resume {args.backbone}/{args.alg} unseen={args.unseen} after round {start}',flush=True)
                del ck,candidates
        for filename in ('rounds.jsonl','validation.jsonl','ga_feedback.jsonl','selection.jsonl'):trim(output/filename,start)

        def payload(round_num):
            return {'fingerprint':digest,'identity':identity,'round':round_num,
                    'method':method.state_dict(),'costs':costs.state_dict(),'selection':selection,
                    'rng':rng_state(train,method.device)}

        def cleanup():
            keep={selection['best_path'],last_best_path}
            for p in (output/'checkpoints').glob('best_round*.pth'):
                if str(p.relative_to(output)) not in keep:p.unlink()

        if selection['stopped_round'] is None:
            for r in range(start,args.rounds):
                started=time.perf_counter();local={};training_before=sum(costs.client_seconds.values())
                if hasattr(method,'prepare_round'):method.prepare_round(r,train,costs)
                for c,loader in train.items():
                    with costs.client(c,method.device):local[c]=method.client_train(c,loader,r)
                    if method.requires_ga_feedback:
                        feedback_started=time.perf_counter()
                        method.observe_ga_before(c,evaluate(method.model,val[c],method.device)['bacc'])
                        elapsed=time.perf_counter()-feedback_started
                        costs.validation_seconds+=elapsed;costs.ga_feedback_seconds+=elapsed
                method.aggregate();costs.communication(method.payloads())
                costs.update_auxiliary_statistics(method)
                if hasattr(method,'round_record'):append(output/'selection.jsonl',method.round_record())
                append(output/'rounds.jsonl',{'round':r+1,'clients':local,
                    'training_seconds':sum(costs.client_seconds.values())-training_before,
                    'round_pre_global_validation_seconds':time.perf_counter()-started})
                stop=False;improved=False
                scores=None
                if method.requires_ga_feedback:
                    feedback_started=time.perf_counter()
                    scores=validate(method,val)
                    elapsed=time.perf_counter()-feedback_started
                    costs.validation_seconds+=elapsed;costs.ga_feedback_seconds+=elapsed
                    feedback=method.finish_ga(r,{c:row['bacc'] for c,row in scores['details']['G_val'].items()})
                    feedback_payloads={c:(len(packet),0) for c,packet in method.ga_feedback_packets().items()}
                    costs.communication(feedback_payloads,evaluation=True,ga_feedback=True)
                    append(output/'ga_feedback.jsonl',{'round':r+1,**feedback,
                        'feedback_upload_bytes':sum(item[0] for item in feedback_payloads.values()),
                        'feedback_encoding':'two_little_endian_float64_scalars_per_source'})
                if (r+1)%args.eval_every==0 or r+1==args.rounds:
                    started=time.perf_counter();costs.communication(method.payloads(evaluation=True),evaluation=True)
                    if scores is None:scores=validate(method,val)
                    costs.validation_seconds+=time.perf_counter()-started
                    x=scores[criterion]
                    selection['best_X'],selection['stop_ref'],selection['bad_evaluations'],improved=update_selection(
                        x,selection['best_X'],selection['stop_ref'],selection['bad_evaluations'],args.min_delta)
                    row={'round':r+1,'selection_metric':criterion,'X_val':x,'improved':improved,
                         'bad_evaluations':selection['bad_evaluations'],**scores,'efficiency':costs.snapshot()}
                    append(output/'validation.jsonl',row)
                    stop=args.patience>0 and selection['bad_evaluations']>=args.patience and r+1>=args.min_train_rounds
                    if improved:
                        selection['best']=copy.deepcopy(row)
                        selection['best_path']=f'checkpoints/best_round{r+1:04d}.pth'
                    print(f'Round {r+1} [{args.eval_metric.upper()}] G_val={scores["G_val"]:.6f} P_val={scores["P_val"]:.6f} '
                          f'{criterion}={x:.6f}{" *best" if improved else ""}; bad={selection["bad_evaluations"]}',flush=True)
                if stop or r+1==args.rounds:
                    selection['stopped_round']=r+1;selection['stopped_early']=bool(stop)
                if improved:
                    path=output/selection['best_path'];atomic_checkpoint(path,payload(r+1));link_checkpoint(best_alias,path)
                if stop or r+1==args.rounds or (r+1)%args.checkpoint_every==0:
                    atomic_checkpoint(last_path,payload(r+1));last_best_path=selection['best_path']
                cleanup()
                if stop:break
        if selection['best'] is None:raise RuntimeError('Training produced no validation checkpoint')
        spec=spec_for(args)
        summary={'fingerprint':digest,'version':spec['version'],'dataset':spec['name'],
          'evaluation_metric':args.eval_metric,
          'backbone':args.backbone,'alg':args.alg,'unseen':args.unseen,
          'model':model_identity,'data':data_identity,'training_protocol':recipe(args),
          'implementation':source_identity(),
          'clients':list(spec['clients']),'classes':list(spec['classes']),
          'initial_logit_scale':getattr(method.model,'initial_logit_scale',None),
          'seed':args.seed,'reference_lr':args.reference_lr,'learning_rate':args.lr,'selection_metric':criterion,
          'best_round':selection['best']['round'],'selection_score':selection['best']['X_val'],
          'G_val':selection['best']['G_val'],'P_val':selection['best']['P_val'],
          'stopped_round':selection['stopped_round'],'stopped_early':selection['stopped_early'],
          'best_checkpoint':str((output/selection['best_path']).resolve()),
          'efficiency_at_best':selection['best']['efficiency'],'efficiency_at_stop':costs.snapshot(),
          'test_evaluated':False,'smoke_samples':args.smoke_samples}
        if getattr(method.model,'lora_summary',None) is not None:
            summary['lora_layout']=method.model.lora_summary
        if getattr(method.model,'mma_summary',None) is not None:
            summary['mma_layout']=method.model.mma_summary
        if getattr(method.model,'adapter_summary',None) is not None:
            summary['adapter_layout']=method.model.adapter_summary
        if getattr(method.model,'classifier_summary',None) is not None:
            summary['classifier_layout']=method.model.classifier_summary
        if getattr(method.model,'lastk_summary',None) is not None:
            summary['lastk_layout']=method.model.lastk_summary
        json_write(summary_path,summary)
        return summary


def evaluate_selected(args,frame,summary,model_identity=None,model_factory=None):
    if summary.get('evaluation_metric','bacc')!=args.eval_metric:
        raise ValueError('Selected checkpoint evaluation metric mismatch')
    fp32(args.seed)
    train,_,test,unseen=make_loaders(frame,args)
    sizes={c:len(loader.dataset) for c,loader in train.items()}
    model=model_factory(args) if model_factory else None
    method=build_federated_method(args,sizes,model=model,identity=model_identity)
    checkpoint=torch.load(summary['best_checkpoint'],map_location='cpu',weights_only=False,mmap=True)
    if checkpoint['fingerprint']!=summary['fingerprint']:raise ValueError('Selected checkpoint fingerprint mismatch')
    method.load_state_dict(checkpoint['method'])
    # Best checkpoint already contains the B collected at that round's validation;
    # no new private upload is needed for this final test.
    metrics=test_capabilities(method,test,unseen)
    return {**summary,**metrics,'test_evaluated':True,'checkpoint_round':checkpoint['round']}


def run_experiment(args,frame=None,data_identity=None,model_identity=None,model_factory=None):
    if frame is None:frame,data_identity=load_frame(args.data_root,args.split_dir,dataset=getattr(args,'dataset','isic'))
    if model_identity is None:model_identity=asset_identity(args.assets,args.backbone)
    if args.validate_only:
        train,val,test,unseen=make_loaders(frame,args)
        info={'recipe':recipe(args),'model':model_identity,'data':data_identity,
              'visible':{c:{'train':len(train[c].dataset),'validation':len(val[c].dataset),'test':len(test[c].dataset)} for c in train},
              'unseen':{'client':args.unseen,'images':len(unseen.dataset)}}
        print(json.dumps(info,ensure_ascii=False,indent=2));return info
    if not args.search:
        with directory_lock(args.output,'.experiment.lock'):
            _,digest=identity_for(args,data_identity,model_identity)
            path=args.output/'result.json'
            if args.resume and path.exists():
                result=json.loads(path.read_text())
                if result['fingerprint']!=digest:raise ValueError('Completed experiment fingerprint mismatch')
                return result
            summary=run_trial(args,frame,data_identity,model_identity,model_factory)
            result=evaluate_selected(args,frame,summary,model_identity,model_factory)
            json_write(path,result);return result
    with directory_lock(args.output):
        search_identity={'configuration':recipe(args),'model':model_identity,'data':data_identity,
            'unseen':args.unseen,'seed':args.seed,'smoke_samples':args.smoke_samples,
            'implementation':source_identity(),'eval_batch':args.eval_batch,
            'multipliers':args.lr_multipliers,'reference_lr':args.reference_lr,'tie_break':'earlier_configured_trial'}
        path=args.output/'search_identity.json'
        if path.exists() and json.loads(path.read_text())!=search_identity:raise ValueError('Search configuration changed')
        json_write(path,search_identity)
        if args.resume and (args.output/'result.json').exists():return json.loads((args.output/'result.json').read_text())
        trials=[]
        for factor in args.lr_multipliers:
            trial=copy.copy(args);trial.search=False;trial.lr=args.reference_lr*factor
            trial.output=args.output/'trials'/f'lr_{factor:g}'
            summary=run_trial(trial,frame,data_identity,model_identity,model_factory)
            trials.append({'multiplier':factor,'summary':summary})
            json_write(args.output/'search_progress.json',{'trials':trials,'selection_metric':selection_metric(args.alg),
                                                         'evaluation_metric':args.eval_metric})
        winner=max(trials,key=lambda t:t['summary']['selection_score'])
        trial=copy.copy(args);trial.search=False;trial.lr=winner['summary']['learning_rate']
        result=evaluate_selected(trial,frame,winner['summary'],model_identity,model_factory)
        result['search']={'selection_metric':selection_metric(args.alg),'evaluation_metric':args.eval_metric,
            'multipliers':args.lr_multipliers,
            'reference_lr':args.reference_lr,'selected_multiplier':winner['multiplier'],
            'trial_scores':[{'multiplier':t['multiplier'],'score':t['summary']['selection_score'],
                            'best_round':t['summary']['best_round'],'stopped_round':t['summary']['stopped_round']} for t in trials],
            'total_training_rounds':sum(t['summary']['stopped_round'] for t in trials),
            'total_communication_bytes':sum(t['summary']['efficiency_at_stop']['communication_bytes'] for t in trials),
            'total_training_seconds':sum(t['summary']['efficiency_at_stop']['training_seconds'] for t in trials),
            'total_validation_seconds':sum(t['summary']['efficiency_at_stop']['validation_seconds'] for t in trials),
            'max_peak_cuda_bytes':max(t['summary']['efficiency_at_stop']['peak_cuda_bytes'] for t in trials),
            'test_evaluations':1,'checkpoint_retention':'all_trials' if args.keep_all_trial_checkpoints else 'selected_trial_only'}
        link_checkpoint(args.output/'best.pth',Path(result['best_checkpoint']))
        json_write(args.output/'result.json',result)
        if not args.keep_all_trial_checkpoints:
            for t in trials:
                if t is winner:continue
                folder=args.output/'trials'/f'lr_{t["multiplier"]:g}'
                for p in (folder/'best.pth',folder/'last.pth',*(folder/'checkpoints').glob('best_round*.pth')):
                    p.unlink(missing_ok=True)
        return result


def main():
    args=parse_args();result=run_experiment(args)
    if not args.validate_only:
        print(json.dumps({k:result[k] for k in ('backbone','alg','unseen','evaluation_metric','best_round','stopped_round','G','P','U','O')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
