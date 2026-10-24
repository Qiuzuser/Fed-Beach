#!/usr/bin/env python3
"""Plan or execute the pinned ISIC benchmark for all CLIP tuning families."""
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
from util.clip.protocol import (ROOT,DEFAULT_DATA,DEFAULT_ASSETS,BACKBONES,METHODS,
    FULL_LORA_METHODS,LORA_METHODS,PROMPT_METHODS,ADAPTER_METHODS,SELECTIVE_METHODS,SOURCE_FILES,json_write,sha256_file)


def make_plan(args):
    groups={'all':METHODS,'full_lora':FULL_LORA_METHODS,'lora':LORA_METHODS,'prompt':PROMPT_METHODS,
            'adapter':ADAPTER_METHODS,'selective':SELECTIVE_METHODS}
    methods=list(groups.get(args.method,(args.method,)))
    backbones=list(BACKBONES) if args.backbones=='both' else [args.backbones]
    folds=range(6) if args.fold=='all' else [int(args.fold)]
    tasks=[]
    for fold in folds:
        for backbone in backbones:
            for method in methods:
                output=args.output_root/backbone/method/f'unseen{fold}_seed{args.seed}'
                command=[args.python,'-u','main_clip.py','--alg',method,'--backbone',backbone,
                    '--data_root',str(args.data_root),'--assets',str(args.assets),'--output',str(output),
                    '--unseen',str(fold),'--seed',str(args.seed),'--batch','32','--eval_batch','32',
                    '--local_epochs','1','--rounds','200','--eval_every','1','--checkpoint_every','10',
                    '--min_train_rounds','50','--patience','40','--min_delta','0.001','--resume']
                if not args.single_lr:command+=['--search']
                tasks.append({'id':f'{backbone}/{method}/fold{fold}','backbone':backbone,'method':method,
                    'fold':fold,'command':command,'output':str(output),'status':'queued',
                    'trials':1 if args.single_lr else 3})
    return tasks


def snapshot_code(code):
    code=Path(code)
    code.mkdir(parents=True,exist_ok=False)
    source_files=set(SOURCE_FILES)
    source_files.update(('tools/__init__.py','tools/clip/__init__.py'))
    source_files.update(('tools/clip/summarize_clip_unified.py','network/__init__.py','network/CLIP/__init__.py',
                         'network/common/__init__.py','run_biomedclip_benchmark.sh',
                         'run_openai_clip_benchmark.sh','tools/clip/run_clip_benchmark.sh','tools/clip/run_clip_unified.py'))
    for name in source_files:
        destination=code/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,destination)
    return {name:sha256_file(code/name) for name in sorted(source_files)}


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('gpus',nargs='?',default=os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    p.add_argument('method',nargs='?',choices=('all','full_lora','lora','prompt','adapter','selective',*METHODS),default='full_lora')
    p.add_argument('fold',nargs='?',choices=('all','0','1','2','3','4','5'),default='all')
    p.add_argument('--backbones',choices=('both',*BACKBONES),default=os.environ.get('CLIP_BACKBONES','both'))
    p.add_argument('--python',default=os.environ.get('CLIP_UNIFIED_PYTHON',str(ROOT/'.venv-clip-unified/bin/python')))
    p.add_argument('--data_root',type=Path,default=Path(os.environ.get('CLIP_UNIFIED_DATA_ROOT',str(DEFAULT_DATA))))
    p.add_argument('--assets',type=Path,default=Path(os.environ.get('CLIP_UNIFIED_ASSETS',str(DEFAULT_ASSETS))))
    p.add_argument('--output_root',type=Path,default=Path(os.environ.get('CLIP_UNIFIED_SAVE_DIR',str(ROOT/'result/CLIP'))))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--single_lr',action='store_true')
    p.add_argument('--plan_only',action='store_true',default=os.environ.get('CLIP_PLAN_ONLY')=='1')
    p.add_argument('--min_free_mib',type=int,default=16000)
    args=p.parse_args()
    if args.min_free_mib<1:p.error('--min_free_mib must be positive')
    gpu_ids=args.gpus.split(',')
    if not gpu_ids or len(set(gpu_ids))!=len(gpu_ids) or any(not v.isdigit() for v in gpu_ids):p.error('GPU IDs must be distinct integer indices')
    for key in ('data_root','assets','output_root'):setattr(args,key,getattr(args,key).resolve())
    tasks=make_plan(args)
    if args.plan_only:
        for task in tasks:print(json.dumps(task,ensure_ascii=False))
        return
    # Independent model entries may start together under the same output root.
    run_id=f"{datetime.now():%Y%m%d_%H%M%S_%f}_{args.backbones}_{os.getpid()}"
    run_dir=args.output_root/'_run'/run_id
    code=run_dir/'code';hashes=snapshot_code(code)
    manifest={'created_at':datetime.now().isoformat(),'controller_pid':os.getpid(),'gpus':gpu_ids,
        'fold_experiments':len(tasks),'training_trials':sum(t['trials'] for t in tasks),'source_root':str(ROOT),
        'code_snapshot':str(code),'files_sha256':hashes,'tasks':tasks}
    json_write(run_dir/'launch_manifest.json',manifest)
    env={**os.environ,'USE_TF':'0','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1',
         'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    env.pop('PYTHONPATH',None)
    for backbone in sorted({t['backbone'] for t in tasks}):
        task=next(t for t in tasks if t['backbone']==backbone)
        with (run_dir/f'preflight_{backbone}.log').open('w') as log:
            subprocess.run(task['command']+['--device','cpu','--validate_only'],cwd=code,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    pending=queue.Queue()
    for t in tasks:pending.put(t)
    lock=threading.RLock();stop=threading.Event();running={}
    status={'status':'running','controller_pid':os.getpid(),'tasks':tasks}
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
            fcntl.flock(gpu_lock,fcntl.LOCK_EX)
            while not pending.empty() and not stop.is_set():
                info=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                if int(info.strip())<args.min_free_mib:
                    stop.wait(30);continue
                try:task=pending.get_nowait()
                except queue.Empty:return
                output=Path(task['output']);output.mkdir(parents=True,exist_ok=True)
                try:
                    with (output/'train.log').open('ab',buffering=0) as log:
                        child=subprocess.Popen(task['command'],cwd=code,env={**env,'CUDA_VISIBLE_DEVICES':gpu},
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                        with lock:
                            running[gpu]=child;task.update(status='running',pid=child.pid,gpu=gpu,started_at=datetime.now().isoformat());persist()
                        rc=child.wait()
                    if rc==0 and not (output/'result.json').is_file():
                        raise RuntimeError('Training exited without a final result.json')
                    with lock:
                        running.pop(gpu,None)
                        task.update(status='interrupted' if stop.is_set() else 'completed' if rc==0 else 'failed',
                                    returncode=rc,ended_at=datetime.now().isoformat());persist()
                except Exception as exc:
                    with lock:
                        running.pop(gpu,None);task.update(status='failed',error=repr(exc));persist()
                finally:pending.task_done()
    persist()
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in gpu_ids]
        for future in futures:future.result()
    status['status']='interrupted' if stop.is_set() else 'completed' if all(t['status']=='completed' for t in tasks) else 'completed_with_failures'
    persist()
    # The two model queues share the combined report; serialize its refresh.
    with (args.output_root/'_summary.lock').open('a') as summary_lock:
        fcntl.flock(summary_lock,fcntl.LOCK_EX)
        subprocess.run([args.python,'tools/clip/summarize_clip_unified.py','--root',str(args.output_root),
                        '--seed',str(args.seed)],cwd=code,env=env,check=True)
    if status['status']!='completed':raise SystemExit(1)


if __name__=='__main__':main()
