#!/usr/bin/env python3
"""Plan or execute a pinned ISIC/GDR benchmark for all CLIP tuning families."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from util.clip.protocol import (ROOT,DEFAULT_ASSETS,BACKBONES,METHODS,
    CLASSIFIER_METHODS,PERSISTENT_SELECTIVE_METHODS,SELECTIVE_ADAMW_LR,SELECTIVE_ADAMW_WEIGHT_DECAY,metric_model_dir,
    FULL_LORA_METHODS,FULL_FT_LR,LORA_LR,FULL_LORA_WEIGHT_DECAY,FULL_FT_ETA_MIN,LORA_ETA_MIN,
    PROMPT_LR,PROMPT_WEIGHT_DECAY,
    ADAPTER_LR,ADAPTER_WEIGHT_DECAY,ADAPTER_ETA_MIN,
    LORA_METHODS,DEFAULT_PROMPT_METHODS,DEFAULT_METHODS,DEFAULT_ADAPTER_METHODS,DEFAULT_SELECTIVE_METHODS,SOURCE_FILES,json_write,sha256_file,
    DATASETS,dataset_spec,EVALUATION_METRICS)


def selected_methods(args):
    groups={'all':DEFAULT_METHODS,'full_lora':FULL_LORA_METHODS,'lora':LORA_METHODS,'prompt':DEFAULT_PROMPT_METHODS,
            'adapter':DEFAULT_ADAPTER_METHODS,'selective':DEFAULT_SELECTIVE_METHODS}
    return list(getattr(args,'methods',None) or groups.get(args.method,(args.method,)))


def make_plan(args):
    methods=selected_methods(args)
    backbones=list(BACKBONES) if args.backbones=='both' else [args.backbones]
    folds=range(6) if args.fold=='all' else [int(args.fold)]
    tasks=[]
    model_dirs={backbone:args.output_root/getattr(args,backbone+'_dir',backbone) for backbone in backbones}
    if getattr(args,'include_zeroshot',False):
        for backbone in backbones:
            output=model_dirs[backbone]/'zeroshot'
            command=[args.python,'-u','tools/clip/run_clip_zeroshot.py',
                     '--backbone',backbone,'--dataset',getattr(args,'dataset','isic'),
                     '--eval_metric',getattr(args,'eval_metric','bacc'),
                     '--data_root',str(args.data_root),'--assets',str(args.assets),
                     '--output_root',str(args.output_root),'--seed',str(args.seed),'--fold',args.fold]
            if model_dirs[backbone]!=args.output_root/backbone:
                command+=['--output_dir',str(output)]
            if getattr(args,'split_dir',None):command+=['--split_dir',str(args.split_dir)]
            tasks.append({'id':f'{backbone}/zeroshot/fold{args.fold}', 'kind':'zeroshot',
                          'backbone':backbone,'method':'zeroshot','fold':args.fold,
                          'command':command,'output':str(output),'status':'queued','trials':0,
                          'result_paths':[str(output/f'unseen{fold}_seed{args.seed}'/'result.json') for fold in folds]})
    for fold in folds:
        for method in methods:
            for backbone in backbones:
                output=model_dirs[backbone]/method/f'unseen{fold}_seed{args.seed}'
                command=[args.python,'-u','main_clip.py','--alg',method,'--backbone',backbone,
                    '--dataset',getattr(args,'dataset','isic'),
                    '--eval_metric',getattr(args,'eval_metric','bacc'),
                    '--data_root',str(args.data_root),'--assets',str(args.assets),'--output',str(output),
                    '--unseen',str(fold),'--seed',str(args.seed),'--batch','32','--eval_batch','32',
                    '--local_epochs','1','--rounds','200','--eval_every','1','--checkpoint_every','10',
                    '--min_train_rounds','50','--patience','40','--min_delta','0.001','--resume']
                fixed_optimizer=method in (*FULL_LORA_METHODS,*DEFAULT_PROMPT_METHODS,*DEFAULT_ADAPTER_METHODS,*PERSISTENT_SELECTIVE_METHODS)
                search_lr=not args.single_lr and not fixed_optimizer
                if method in FULL_LORA_METHODS:
                    command+=['--lr',str(FULL_FT_LR if method=='fedavg' else LORA_LR),
                              '--weight_decay',str(FULL_LORA_WEIGHT_DECAY),
                              '--eta_min',str(FULL_FT_ETA_MIN if method=='fedavg' else LORA_ETA_MIN)]
                elif method in DEFAULT_PROMPT_METHODS:
                    command+=['--lr',str(PROMPT_LR),'--weight_decay',str(PROMPT_WEIGHT_DECAY)]
                elif method in DEFAULT_ADAPTER_METHODS:
                    command+=['--lr',str(ADAPTER_LR),'--weight_decay',str(ADAPTER_WEIGHT_DECAY),
                              '--eta_min',str(ADAPTER_ETA_MIN)]
                    if method=='pfedmma':command+=['--mma_start','5','--mma_end','12']
                elif method in PERSISTENT_SELECTIVE_METHODS:
                    command+=['--lr',str(SELECTIVE_ADAMW_LR),'--weight_decay',str(SELECTIVE_ADAMW_WEIGHT_DECAY),'--eta_min','0']
                    if method=='fedavg_lastk':command+=['--last_k',str(getattr(args,'last_k',4))]
                if search_lr:command+=['--search']
                classifier=getattr(args,'classifier_head',None)
                if classifier is None:classifier=method in CLASSIFIER_METHODS
                command+=['--classifier_head' if classifier else '--no_classifier_head']
                if classifier and not getattr(args,'eval_metric',None):
                    command[command.index('--eval_metric')+1]='auc' if method in PERSISTENT_SELECTIVE_METHODS else 'acc'
                if getattr(args,'split_dir',None):command+=['--split_dir',str(args.split_dir)]
                tasks.append({'id':f'{backbone}/{method}/fold{fold}','kind':'training','backbone':backbone,'method':method,
                    'fold':fold,'command':command,'output':str(output),'status':'queued',
                    'trials':3 if search_lr else 1})
    return tasks


def snapshot_code(code):
    code=Path(code)
    code.mkdir(parents=True,exist_ok=False)
    source_files=set(SOURCE_FILES)
    source_files.update(('tools/__init__.py','tools/clip/__init__.py'))
    source_files.update(('tools/clip/summarize_clip_unified.py','network/__init__.py','network/CLIP/__init__.py',
                         'network/common/__init__.py','run_biomedclip_benchmark.sh',
                         'run_openai_clip_benchmark.sh','tools/clip/run_clip_benchmark.sh','tools/clip/run_clip_unified.py',
                         'tools/clip/run_clip_zeroshot.py'))
    for name in source_files:
        destination=code/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,destination)
    return {name:sha256_file(code/name) for name in sorted(source_files)}


def gpu_availability(gpu, idle_only=False):
    fields='uuid,memory.free' if idle_only else 'memory.free'
    info=subprocess.check_output(['nvidia-smi',f'--id={gpu}',f'--query-gpu={fields}',
                                  '--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    if not idle_only:return {'free_mib':int(info),'compute_pids':[]}
    uuid, free = [part.strip() for part in info.split(',')]
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader,nounits'],text=True,timeout=15)
    pids=[]
    for line in processes.splitlines():
        if not line.strip():continue
        process_uuid, pid = [part.strip() for part in line.split(',')]
        if process_uuid==uuid:pids.append(int(pid))
    return {'uuid':uuid,'free_mib':int(free),'compute_pids':pids}


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('gpus',nargs='?',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    p.add_argument('method',nargs='?',choices=('all','full_lora','lora','prompt','adapter','selective',*METHODS),default='full_lora')
    p.add_argument('fold',nargs='?',choices=('all','0','1','2','3','4','5'),default='all')
    p.add_argument('--methods',nargs='+',choices=METHODS,help='Explicit method list overriding the method/group positional argument')
    p.add_argument('--backbones',choices=('both',*BACKBONES),default=os.environ.get('CLIP_BACKBONES','both'))
    p.add_argument('--python',default=os.environ.get('CLIP_UNIFIED_PYTHON',str(ROOT/'.venv-clip-unified/bin/python')))
    p.add_argument('--dataset',choices=DATASETS,default=os.environ.get('CLIP_DATASET','isic'))
    p.add_argument('--eval_metric',choices=EVALUATION_METRICS,default=None)
    p.add_argument('--classifier_head',action='store_true',help='Shared image classifier + image/class-text CE, fixed 1:1 loss and probability fusion')
    p.add_argument('--no_classifier_head',dest='classifier_head',action='store_false',
                   help='Explicitly plan historical experiments without the shared image head')
    p.set_defaults(classifier_head=None)
    p.add_argument('--data_root',type=Path,default=os.environ.get('CLIP_UNIFIED_DATA_ROOT'))
    p.add_argument('--split_dir',type=Path,default=None)
    p.add_argument('--assets',type=Path,default=Path(os.environ.get('CLIP_UNIFIED_ASSETS',str(DEFAULT_ASSETS))))
    p.add_argument('--output_root',type=Path,default=os.environ.get('CLIP_UNIFIED_SAVE_DIR'))
    p.add_argument('--biomedclip_dir',default=None,help='BiomedCLIP folder name under output_root')
    p.add_argument('--openai_clip_dir',default=None,help='OpenAI CLIP folder name under output_root')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--last_k',type=int,default=4,choices=range(1,13),
                   help='fedavg_lastk: fixed final visual block count (default 4)')
    p.add_argument('--single_lr',action='store_true',help='Disable LR search for retained methods; Full FT/LoRA, default Prompt/Adapter and Last-k/FedSPU/SPIDER already use one initial LR')
    p.add_argument('--include_zeroshot',action='store_true',help='Queue frozen pretrained evaluation before training')
    p.add_argument('--idle_only',action='store_true',help='Wait until a GPU has no compute processes before assigning a task')
    p.add_argument('--plan_only',action='store_true',default=os.environ.get('CLIP_PLAN_ONLY')=='1')
    p.add_argument('--min_free_mib',type=int,default=16000)
    args=p.parse_args()
    methods=selected_methods(args)
    dual_heads=args.classifier_head is not False and any(m in CLASSIFIER_METHODS for m in methods)
    if args.eval_metric is None:
        args.eval_metric='auc' if set(methods).issubset(PERSISTENT_SELECTIVE_METHODS) else 'acc' if dual_heads or args.include_zeroshot else 'bacc'
    if dual_heads and args.eval_metric not in ('acc','auc'):
        p.error('Dual-head experiments support ACC or AUC; use --no_classifier_head for historical BACC runs')
    if args.classifier_head and any(m not in CLASSIFIER_METHODS for m in methods):
        p.error('--classifier_head supports Full FT, default LoRA/Prompt/Adapter methods, fedavg_lastk, fedspu and spiderclip')
    for backbone in BACKBONES:
        if getattr(args,backbone+'_dir') is None:
            setattr(args,backbone+'_dir',metric_model_dir(backbone,args.eval_metric))
    for name in (args.biomedclip_dir,args.openai_clip_dir):
        if not name or name in ('.','..') or Path(name).name!=name:p.error('Model directories must be single folder names')
    if args.biomedclip_dir==args.openai_clip_dir:p.error('Model directories must be distinct')
    if args.data_root is None:args.data_root=dataset_spec(args.dataset)['data_root']
    if args.output_root is None:
        args.output_root=(ROOT/('result' if args.dataset=='gdr' else f'result/CLIP_ISIC_{args.eval_metric.upper()}')
                          if args.eval_metric in ('acc','auc') else
                          ROOT/('result/CLIP_GDR_70_10_20_v2' if args.dataset=='gdr' else 'result/CLIP'))
    if args.split_dir is not None:args.split_dir=args.split_dir.resolve()
    if args.min_free_mib<1:p.error('--min_free_mib must be positive')
    gpu_ids=args.gpus.split(',')
    if not gpu_ids or len(set(gpu_ids))!=len(gpu_ids) or any(not v.isdigit() for v in gpu_ids):p.error('GPU IDs must be distinct integer indices')
    for key in ('data_root','assets','output_root'):setattr(args,key,getattr(args,key).resolve())
    tasks=make_plan(args)
    if args.methods and len(set(args.methods))!=len(args.methods):p.error('--methods must be unique')
    if args.plan_only:
        for task in tasks:print(json.dumps(task,ensure_ascii=False))
        return
    # Independent model entries may start together under the same output root.
    run_id=f"{datetime.now():%Y%m%d_%H%M%S_%f}_{args.backbones}_{os.getpid()}"
    run_dir=args.output_root/'_run'/run_id
    code=run_dir/'code';hashes=snapshot_code(code)
    manifest={'created_at':datetime.now().isoformat(),'controller_pid':os.getpid(),'gpus':gpu_ids,
        'queued_tasks':len(tasks),'fold_experiments':sum(t['kind']=='training' for t in tasks),
        'zeroshot_folds':sum(len(t['result_paths']) for t in tasks if t['kind']=='zeroshot'),
        'training_trials':sum(t['trials'] for t in tasks),'source_root':str(ROOT),
        'dataset':args.dataset,'evaluation_metric':args.eval_metric,
        'idle_only':args.idle_only,'min_free_mib':args.min_free_mib,
        'model_directories':{b:str(args.output_root/getattr(args,b+'_dir')) for b in {t['backbone'] for t in tasks}},
        'code_snapshot':str(code),'files_sha256':hashes,'tasks':tasks}
    json_write(run_dir/'launch_manifest.json',manifest)
    env={**os.environ,'USE_TF':'0','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1',
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    env.pop('PYTHONPATH',None)
    for backbone in sorted({t['backbone'] for t in tasks}):
        task=next(t for t in tasks if t['backbone']==backbone and t['kind']=='training')
        with (run_dir/f'preflight_{backbone}.log').open('w') as log:
            subprocess.run(task['command']+['--device','cpu','--validate_only'],cwd=code,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    pending=queue.Queue()
    for t in tasks:pending.put(t)
    lock=threading.RLock();stop=threading.Event();running={}
    status={'status':'running','controller_pid':os.getpid(),'tasks':tasks,
            'gpu_states':{gpu:{'state':'waiting'} for gpu in gpu_ids}}
    def persist():
        with lock:
            status['updated_at']=datetime.now().isoformat()
            status['counts']={s:sum(t['status']==s for t in tasks) for s in ('queued','running','completed','failed','interrupted')}
            json_write(run_dir/'queue_status.json',status)
    def shutdown(signum,frame):
        stop.set()
        with lock:
            for child in running.values():child.terminate()
    signal.signal(signal.SIGTERM,shutdown);signal.signal(signal.SIGINT,shutdown)
    def worker(gpu):
        locks=args.output_root/'_gpu_locks';locks.mkdir(exist_ok=True)
        with (locks/f'gpu{gpu}.lock').open('a') as gpu_lock:
            while not pending.empty() and not stop.is_set():
                try:
                    fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    with lock:
                        status['gpu_states'][gpu]={'state':'waiting_for_gpu_lock'};persist()
                    stop.wait(15);continue
                try:
                    info=gpu_availability(gpu,args.idle_only)
                except (OSError,ValueError,subprocess.SubprocessError) as exc:
                    fcntl.flock(gpu_lock,fcntl.LOCK_UN)
                    with lock:
                        status['gpu_states'][gpu]={'state':'waiting_for_gpu_query','error':repr(exc)};persist()
                    stop.wait(30);continue
                if info['free_mib']<args.min_free_mib or info['compute_pids']:
                    fcntl.flock(gpu_lock,fcntl.LOCK_UN)
                    with lock:
                        status['gpu_states'][gpu]={'state':'waiting_for_free_gpu',**info};persist()
                    stop.wait(30);continue
                try:task=pending.get_nowait()
                except queue.Empty:return
                output=Path(task['output']);output.mkdir(parents=True,exist_ok=True)
                try:
                    with (output/'train.log').open('ab',buffering=0) as log:
                        child=subprocess.Popen(task['command'],cwd=code,env={**env,'CUDA_VISIBLE_DEVICES':gpu},
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                        with lock:
                            running[gpu]=child;task.update(status='running',pid=child.pid,gpu=gpu,started_at=datetime.now().isoformat())
                            status['gpu_states'][gpu]={'state':'running','task':task['id'],'pid':child.pid};persist()
                        rc=child.wait()
                    expected=task.get('result_paths',[str(output/'result.json')])
                    if rc==0 and not all(Path(path).is_file() for path in expected):
                        raise RuntimeError('Task exited without all expected result.json files')
                    with lock:
                        running.pop(gpu,None)
                        status['gpu_states'][gpu]={'state':'idle'}
                        task.update(status='interrupted' if stop.is_set() else 'completed' if rc==0 else 'failed',
                                    returncode=rc,ended_at=datetime.now().isoformat());persist()
                except Exception as exc:
                    with lock:
                        running.pop(gpu,None);task.update(status='failed',error=repr(exc));persist()
                finally:
                    pending.task_done()
                    fcntl.flock(gpu_lock,fcntl.LOCK_UN)
                # Let existing evaluation queues acquire the shared GPU lock between tasks.
                if not pending.empty():stop.wait(1)
    persist()
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in gpu_ids]
        for future in futures:future.result()
    status['status']='interrupted' if stop.is_set() else 'completed' if all(t['status']=='completed' for t in tasks) else 'completed_with_failures'
    persist()
    # The two model queues share the combined report; serialize its refresh.
    with (args.output_root/'_summary.lock').open('a') as summary_lock:
        fcntl.flock(summary_lock,fcntl.LOCK_EX)
        command=[args.python,'tools/clip/summarize_clip_unified.py','--root',str(args.output_root),
                 '--seed',str(args.seed),'--eval_metric',args.eval_metric]
        if (args.biomedclip_dir,args.openai_clip_dir)!=BACKBONES:
            command+=['--model_dirs',args.biomedclip_dir,args.openai_clip_dir,
                      '--output',str(run_dir/'results.md')]
        subprocess.run(command,cwd=code,env=env,check=True)
    if status['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()
