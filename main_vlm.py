#!/usr/bin/env python3
"""Single training entry for all 14 native LLaVA-Med/NeXT federated methods."""
import argparse
import fcntl
import json
import importlib.metadata
import math
from pathlib import Path
import time
import torch

from util.vlm.protocol import (ROOT, BACKBONES,
    configure_precision, rng_state, restore_rng, sha256, digest, json_write)
from util.common.benchmark_protocol import update_selection
from datautil.vlm.vlm_split import ROOT as DATA_ROOT
from datautil.vlm.vlm_unified import load_data, loader
from util.vlm.registry import SUPPORTED_METHODS, family_for, protocol_for, reference_lr, factories_for
from util.vlm.optimization import REFERENCE_LR
from network.VLM.unified import asset_identity
from util.vlm.metrics import evaluate, evaluate_visible


def add_prompt_arguments(parser):
    parser.add_argument('--prompt_projector',choices=('trainable',),default='trainable',
        help='Prompt always trains and shares the complete pretrained Projector')
    parser.add_argument('--fedpgp_rank',type=int,default=4)
    parser.add_argument('--fedpgp_mu',type=float,default=1.)
    parser.add_argument('--fedpgp_temperature',type=float,default=.5)
    parser.add_argument('--fedpha_ratio',type=float,default=.8,
        help='FedPHA released reduced-SVD ratio; cutoff=int(len(S)*(1-ratio))')
    parser.add_argument('--fedpha_alpha',type=float,default=1.,
        help='FedPHA push margin between normalized pre-answer context features')
    parser.add_argument('--kgcoop_weight',type=float,default=1.,
        help='f-KgCoOp feature knowledge loss weight; FLiP uses 1; 0 is an explicit ablation')
    parser.add_argument('--trip_experts',type=int,default=4)
    parser.add_argument('--trip_capacity_train',type=float,default=1.)
    parser.add_argument('--trip_capacity_infer',type=float,default=2.)
    parser.add_argument('--trip_cluster_iters',type=int,default=100)
    parser.add_argument('--trip_cache_size',type=int,default=4096)
    parser.add_argument('--trip_cpu_threads',type=int,default=4)
    parser.add_argument('--trip_anchor',type=float,default=1.)
    parser.add_argument('--prompt_loss_chunk_tokens',type=int,default=128)


def add_adapter_arguments(parser):
    parser.add_argument('--ditto_lambda',type=float,default=1.,
        help='Ditto personal objective adds lambda/2 times summed squared distance to round-start global parameters')
    parser.add_argument('--ga_step_size',type=float,default=.2,
        help='FedDG-GA released accuracy-branch base step (visible validation feedback only)')
    parser.add_argument('--blend_gamma',type=float,default=.09,
        help='BLEND private-feature fusion fraction; paper main-experiment value 0.09')
    parser.add_argument('--blend_lambda',type=float,default=.2,
        help='BLEND fusion-CE weight; anchor CE weight is 1-lambda; paper default 0.2')
    parser.add_argument('--blend_loss_chunk_tokens',type=int,default=128,
        help='Memory chunk for exact answer-token vocabulary CE in both BLEND branches')
    parser.add_argument('--mmapp_train_scale',type=float,default=.01,
        help='MMA++ main Adapter residual scale; official cross-domain recipe')
    parser.add_argument('--mmapp_test_scale',type=float,default=.005,
        help='MMA++ fixed evaluation scale, recorded before validation or unseen evaluation')
    parser.add_argument('--mmapp_weight',type=float,default=1.,
        help='MMA++ per-QA visual/text scale consistency coefficient; official cross-domain recipe')
    parser.add_argument('--mmapp_loss_chunk_tokens',type=int,default=128,
        help='Memory chunk for exact MMA++ answer/EOS vocabulary CE')


def add_selective_arguments(parser):
    parser.add_argument('--spu_target_fraction',type=float,default=2/32,
        help='Target active scalar fraction in LLM blocks, default 2/32; visual budget separately matches two of the 23 effective CLIP blocks')
    parser.add_argument('--sel_balance',type=float,default=5.,
        help='Historical Layer FT joint-selection penalty; fixed Last2 does not perform layer selection')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--alg',choices=SUPPORTED_METHODS,default='fedavglora_vlm')
    p.add_argument('--backbone',choices=BACKBONES,default='llava_med')
    p.add_argument('--model_path',type=Path)
    p.add_argument('--vision_path',type=Path,default=ROOT/'checkpoints/VLM/clip-vit-large-patch14-336')
    p.add_argument('--source_path',type=Path)
    p.add_argument('--data_root',type=Path,default=DATA_ROOT)
    p.add_argument('--split_dir',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--unseen',type=int,choices=range(4),default=0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cuda')
    p.add_argument('--rounds',type=int,default=200)
    p.add_argument('--batch_size','--micro_batch',dest='micro_batch',type=int,default=64,
        help='Physical QA batch size; formal runs use 64 without gradient accumulation')
    p.add_argument('--accumulation',type=int,default=1)
    p.add_argument('--max_length',type=int,default=4096)
    p.add_argument('--lr',type=float)
    p.add_argument('--projector_lr',type=float,default=REFERENCE_LR)
    p.add_argument('--optimizer_device',choices=('auto','cpu','model'),default='auto')
    p.add_argument('--gradient_checkpointing',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--pego_lambda',type=float,default=1e-3)
    p.add_argument('--pego_chunk_rows',type=int,default=256)
    p.add_argument('--selection_policy',choices=('balanced','objective'),default='objective',
        help='Current protocol requires objective: G/U methods select G_val, personalized methods select P_val')
    p.add_argument('--min_train_rounds',type=int,default=50)
    p.add_argument('--patience',type=int,default=40)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--defer_test',action='store_true',help='Train/select using validation only; later --resume evaluates the chosen run')
    p.add_argument('--validate_only',action='store_true')
    p.add_argument('--data_only',action='store_true',help='Validate retained QA manifests without model assets')
    p.add_argument('--smoke_samples',type=int,default=0,help='Explicit non-benchmark subset size per split')
    add_prompt_arguments(p.add_argument_group("Prompt"))
    add_adapter_arguments(p.add_argument_group("Adapter"))
    add_selective_arguments(p.add_argument_group("Selective"))
    args=p.parse_args(argv)
    protocol=protocol_for(args.alg)
    if args.model_path is None:args.model_path=ROOT/'checkpoints/VLM'/BACKBONES[args.backbone]['model'].split('/')[-1]
    if args.source_path is None:args.source_path=ROOT/'checkpoints/VLM/sources'/BACKBONES[args.backbone]['source_dir']
    if args.output is None:args.output=ROOT/'result/VLM'/protocol.VERSION/args.backbone/args.alg/f'unseen{args.unseen}_seed{args.seed}'
    if args.lr is None:args.lr=reference_lr(args.alg)
    if args.optimizer_device=='auto':args.optimizer_device='cpu' if args.alg=='fedavg_vlm' else 'model'
    if not 1<=args.rounds<=200 or min(args.micro_batch,args.accumulation,args.max_length,args.pego_chunk_rows)<1:
        p.error('Invalid rounds, batch, sequence length or PEGO memory chunk size')
    if args.smoke_samples<0 or args.patience<1 or args.min_train_rounds<1:p.error('Invalid training budget')
    if not args.smoke_samples and (args.rounds<50 or args.micro_batch!=64 or args.accumulation!=1 or args.max_length!=4096
                                   or args.min_train_rounds!=50 or args.patience!=40):
        p.error('Formal protocol requires budget50..200, batch64 without gradient accumulation, length4096, minimum50 and patience40')
    if any(not math.isfinite(v) or v<=0 for v in (args.lr,args.projector_lr)) or not math.isfinite(args.pego_lambda) or args.pego_lambda<0:
        p.error('Learning rates must be finite/positive; PEGO coefficient finite/nonnegative')
    if family_for(args.alg)=='prompt':
        if min(args.fedpgp_rank,args.trip_experts,args.trip_cluster_iters,args.trip_cpu_threads,args.prompt_loss_chunk_tokens)<1:
            raise ValueError('Prompt rank/expert/iteration/chunk sizes must be positive')
        if args.trip_experts>1024 or args.trip_cache_size<0:raise ValueError('Invalid prompt routing budget')
        if any(not math.isfinite(v) or v<0 for v in (args.fedpgp_mu,args.trip_anchor,args.kgcoop_weight)):
            raise ValueError('Prompt regularization coefficients must be finite and nonnegative')
        if not math.isfinite(args.fedpgp_temperature) or args.fedpgp_temperature<=0:raise ValueError('FedPGP temperature must be positive')
        if not math.isfinite(args.fedpha_ratio) or not 0<args.fedpha_ratio<1:
            raise ValueError('FedPHA SVD ratio must be finite and strictly between zero and one')
        if not math.isfinite(args.fedpha_alpha) or args.fedpha_alpha<=0:
            raise ValueError('FedPHA push margin must be finite and positive')
        if any(not math.isfinite(v) or v<1 for v in (args.trip_capacity_train,args.trip_capacity_infer)):
            raise ValueError('TRIP capacity factors must be finite and at least one')
    if family_for(args.alg)=='adapter':
        if any(not math.isfinite(v) or v<0 for v in (args.ditto_lambda,args.ga_step_size)):
            raise ValueError('Ditto/GA coefficients must be finite and nonnegative')
    protocol.contract(args)
    return args


def save_checkpoint(path,state):
    temporary=path.with_name(path.name+'.tmp');torch.save(state,temporary);temporary.replace(path)


def run(args,data=None,assets=None,model_factory=None,stop_after=None, *,
        method_factory=None, contract_factory=None, implementation_files=None):
    protocol=protocol_for(args.alg)
    if contract_factory is None:contract_factory=protocol.contract
    if implementation_files is None:implementation_files=protocol.SOURCE_FILES
    recipe=contract_factory(args)
    configure_precision(args.seed)
    sources,target,data_metadata=load_data(args) if data is None else data
    if args.data_only:
        print(json.dumps({'fold':args.unseen,'train_QA':{c:len(s['train']) for c,s in sources.items()},
                          'unseen_QA':len(target),'data':data_metadata},ensure_ascii=False));return
    if assets is None:
        assets=asset_identity(args)
        if args.alg=='trip_vlm':assets['packages']['scipy']=importlib.metadata.version('scipy')
    implementation={name:sha256(ROOT/name) for name in implementation_files}
    selected_metric=recipe['selection_metric']
    identity={'version':recipe['version'],'protocol':recipe,'data':data_metadata,'model':assets,
              'implementation':{'files':implementation,'sha256':digest(implementation)}}
    # JSON-normalize integer client keys before comparing with the on-disk identity.
    identity=json.loads(json.dumps(identity))
    fingerprint=digest(identity)
    if args.validate_only:print(json.dumps(identity,ensure_ascii=False,indent=2));return identity
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'run.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity_path=args.output/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise ValueError('Output belongs to a different model, data, recipe or implementation')
    if not args.resume and any((args.output/name).exists() for name in ('best.pth','last.pth','rounds.jsonl')):
        raise FileExistsError('Existing training state: use --resume or a fresh output directory')
    json_write(identity_path,identity)
    if model_factory is None or method_factory is None:
        default_model,default_method=factories_for(args.alg)
        if model_factory is None:model_factory=default_model
        if method_factory is None:method_factory=default_method
    model=model_factory(args)
    method=method_factory(args,model,{c:len(s['train']) for c,s in sources.items()})
    structure={'reference_parameters':model.reference_parameters,
        getattr(model,'layout_kind','prompt_layout' if hasattr(model,'prompt_bank') else 'lora_targets'):model.layout,'trainable_parameters':{
            n:{'shape':list(p.shape),'dtype':str(p.dtype),'private':n in method.private_names}
            for n,p in method.params.items()}}
    if hasattr(method,'parameter_branches'):
        structure['parameter_branches']=method.parameter_branches()
        structure['trainable_parameters_description']='physical tensor layout; independent logical copies are listed in parameter_branches'
    json_write(args.output/'model_structure.json',structure)
    selection={'best':None,'stop_ref':None,'bad':0,'best_round':None}
    finished=False
    if args.resume:
        candidates=[]
        for name in ('best.pth','last.pth'):
            path=args.output/name
            if path.exists():
                saved=torch.load(path,map_location='cpu',weights_only=False)
                if saved['fingerprint']!=fingerprint:raise ValueError('Incompatible checkpoint identity')
                candidates.append((saved['round'],name=='last.pth',path))
                del saved
        if candidates:
            saved=torch.load(max(candidates)[2],map_location='cpu',weights_only=False)
            method.load_state_dict(saved['method']);selection=saved['selection'];finished=saved['finished']
            restore_rng(saved['rng']);del saved
            # Discard log records beyond the newest complete checkpoint after an interrupted round.
            history=args.output/'rounds.jsonl'
            if history.exists():
                kept=[line for line in history.read_text().splitlines() if json.loads(line)['round']<=method.completed_rounds]
                history.write_text('\n'.join(kept)+('\n' if kept else ''))
    for round_idx in range(method.completed_rounds,args.rounds):
        if finished:break
        if hasattr(method,'prepare_round'):
            # Fresh training-only loaders keep probing separate from the local
            # optimization epoch. Validation/test/U never enter selection.
            method.prepare_round(round_idx,{c:loader(s['train'],args,c,round_idx) for c,s in sources.items()})
        components=[]
        for client,splits in sources.items():
            components.append(method.train_client(client,loader(splits['train'],args,client,round_idx),round_idx))
            if getattr(method,'needs_aggregation_feedback',False):
                # Evaluate before the next serial client replaces these local weights.
                # The held-out domain and visible test splits never enter GA feedback.
                saved_rng=rng_state();feedback_start=time.monotonic()
                try:
                    feedback=evaluate(method.local_model(client),splits['validation'],args,client,
                        args.output/'predictions'/f'round{round_idx+1:04d}'/'ga_local_validation'/f'client{client}.jsonl',
                        round_idx+1,f'{fingerprint}:round{round_idx+1}:local{client}','GA_local_validation')
                finally:
                    restore_rng(saved_rng)
                method.observe_client_validation(client,feedback,time.monotonic()-feedback_start)
        method.aggregate();completed=method.completed_rounds
        metrics=evaluate_visible(method,sources,args,'validation',completed,
            f'{fingerprint}:round{completed}',args.output/'predictions'/f'round{completed:04d}'/'validation')
        if getattr(method,'needs_aggregation_feedback',False):
            method.adjust_aggregation_weights(round_idx,metrics['clients']['G'])
        g=metrics['G']['All']['accuracy'];personal=metrics['P']['All']['accuracy']
        values={'G_val':g,'P_val':personal,'balanced_val':(g+personal)/2}
        x=values[selected_metric]
        best,reference,bad,improved=update_selection(x,selection['best'],selection['stop_ref'],selection['bad'],.001)
        selection.update(best=best,stop_ref=reference,bad=bad)
        if improved:selection['best_round']=completed
        finished=completed==args.rounds or (completed>=args.min_train_rounds and bad>=args.patience)
        checkpoint={'fingerprint':fingerprint,'round':completed,'method':method.state_dict(),
                    'selection':dict(selection),'rng':rng_state(),'finished':finished,
                    'validation':metrics,'efficiency':method.efficiency()}
        if improved:save_checkpoint(args.output/'best.pth',checkpoint)
        if completed%10==0 or finished or stop_after==completed:save_checkpoint(args.output/'last.pth',checkpoint)
        with (args.output/'rounds.jsonl').open('a') as stream:
            stream.write(json.dumps({'round':completed,**values,'X_val':x,'components':components,
                'selection':selection,'efficiency':checkpoint['efficiency']},allow_nan=False)+'\n')
        print(f'round={completed} {selected_metric}={x:.8f} best_round={selection["best_round"]}',flush=True)
        if stop_after==completed and not finished:return None
    stopped_round=method.completed_rounds;efficiency_stop=method.efficiency()
    training={'fingerprint':fingerprint,'best_validation':selection['best'],
              'best_round':selection['best_round'],'stopped_round':stopped_round,
              'selection_metric':selected_metric,'efficiency_at_stop':efficiency_stop,
              'smoke_samples':args.smoke_samples}
    json_write(args.output/'training.json',training)
    if args.defer_test:return training
    saved=torch.load(args.output/'best.pth',map_location='cpu',weights_only=False)
    method.load_state_dict(saved['method']);best_round=saved['round']
    before_eval=method.efficiency()
    visible=evaluate_visible(method,sources,args,'test',best_round,'best.pth',args.output/'predictions'/'best'/'test')
    unseen=evaluate(method.global_model(),target,args,args.unseen,args.output/'predictions'/'best'/'U.jsonl',
                    best_round,'best.pth','U')
    method.observe_memory()
    efficiency_best=method.efficiency()
    final_eval_bytes=efficiency_best['communication_bytes']-before_eval['communication_bytes']
    efficiency_stop['final_evaluation_bytes']=final_eval_bytes
    efficiency_stop['communication_bytes']+=final_eval_bytes
    for key in efficiency_stop['communication']:
        efficiency_stop['communication'][key]+=efficiency_best['communication'][key]-before_eval['communication'][key]
    for key in ('peak_cuda_bytes','peak_cuda_reserved_bytes'):
        efficiency_stop[key]=max(efficiency_stop[key],efficiency_best[key])
    g=visible['G']['All']['accuracy'];personal=visible['P']['All']['accuracy'];u=unseen['All']['accuracy']
    overall={}
    for kind in ('All','Open','Closed'):
        values=[visible['G'][kind]['accuracy'],visible['P'][kind]['accuracy'],unseen[kind]['accuracy']]
        overall[kind]={'metric':recipe['evaluation']['metrics'][kind],
                       'accuracy':None if any(x is None for x in values) else sum(values)/3}
    result={**identity,'fingerprint':fingerprint,'fold':args.unseen,'seed':args.seed,'best_round':best_round,'stopped_round':stopped_round,
        'selection_metric':selected_metric,'best_validation':selection['best'],
        'G':g,'P':personal,'U':u,'O':(g+personal+u)/3,
        'metrics':{**visible,'U':unseen,'O':overall},'efficiency_at_best':efficiency_best,'efficiency_at_stop':efficiency_stop,
        'test_evaluated':True,'smoke_samples':args.smoke_samples}
    json_write(args.output/'result.json',result)
    return result


def main(argv=None):
    return run(parse_args(argv))


if __name__=='__main__':main()
