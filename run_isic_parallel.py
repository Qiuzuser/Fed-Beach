#!/usr/bin/env python3
"""
Parallel benchmark runner for Fed-ISIC2019.
Distributes 70 jobs (14 methods x 5 folds) across N GPUs.

Usage:
    python run_isic_parallel.py               # use all 8 GPUs
    python run_isic_parallel.py --gpus 0 1 2  # use GPUs 0,1,2
"""
import argparse
import os
import queue
import subprocess
import threading
import time

PYTHON = '/root/miniconda3/envs/qkyfedllm/bin/python'

DATASET   = 'fed_isic2019'
ROOT_DIR  = './data/'
SAVE_BASE = './cks_isic/'
LOG_DIR   = './logs_isic/'
SEED      = 0
N_CLIENTS = 5

COMMON = f'--dataset {DATASET} --root_dir {ROOT_DIR} --device cuda --seed {SEED}'

EXPERIMENTS = [
    ('zeroshot',
     '--alg zeroshot --model biomedclip_zeroshot '
     '--iters 1 --wk_iters 1 --lr 1e-4 --batch 32'),
    ('fedavg_fullft',
     '--alg fedavg --model biomedclip '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32'),
    ('promptfl',
     '--alg promptfl --model biomedclip_prompt '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32 --n_ctx 16'),
    ('fedotp',
     '--alg fedotp --model biomedclip_otp '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32 '
     '--n_ctx 8 --n_ctx_local 8 --lam_ot 0.1 --ot_eps 0.1 --ot_iters 50'),
    ('fedapt',
     '--alg fedapt --model biomedclip_apt '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32 '
     '--n_ctx 8 --n_ctx_local 8 --apt_heads 4'),
    ('fedclip',
     '--alg fedclip --model biomedclip_fedclip '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32'),
    ('facmic',
     '--alg facmic --model biomedclip_facmic '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32'),
    ('clipadapter',
     '--alg clipadapter --model biomedclip_adapter '
     '--iters 100 --wk_iters 1 --lr 1e-3 --batch 32'),
    ('fedavglora',
     '--alg fedavglora --model biomedclip_lora '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32 --lora_r 8 --lora_alpha 8.0'),
    ('fedsalora',
     '--alg fedsalora --model biomedclip_lora '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32 --lora_r 8 --lora_alpha 8.0'),
    ('ffalora',
     '--alg ffalora --model biomedclip_ffalora '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32 --lora_r 8 --lora_alpha 8.0'),
    ('lppp',
     '--alg lppp --model biomedclip_lppp '
     '--iters 100 --wk_iters 1 --lr 1e-2 --batch 32'),
    ('bitfit',
     '--alg bitfit --model biomedclip_bitfit '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32'),
    ('lastkblocks',
     '--alg lastkblocks --model biomedclip_lastkblocks '
     '--iters 100 --wk_iters 1 --lr 1e-4 --batch 32 --last_k 4'),
]


def build_job_queue():
    q = queue.Queue()
    for tag, extra_args in EXPERIMENTS:
        for unseen in range(N_CLIENTS):
            q.put((tag, unseen, extra_args))
    return q


def gpu_worker(gpu_id, job_queue, lock, counters):
    while True:
        try:
            tag, unseen, extra_args = job_queue.get_nowait()
        except queue.Empty:
            break

        fold_tag = f'{tag}_fold{unseen}'
        log_path = os.path.join(LOG_DIR, f'{fold_tag}.log')
        save_path = os.path.join(SAVE_BASE, fold_tag)

        cmd = (
            f'{PYTHON} main.py {COMMON} '
            f'--unseen_client {unseen} {extra_args} '
            f'--save_path {save_path}/'
        )

        with lock:
            print(f'  [GPU {gpu_id}] START  {fold_tag}')

        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['HF_HUB_OFFLINE'] = '1'

        t0 = time.time()
        with open(log_path, 'w') as f:
            ret = subprocess.run(cmd.split(), env=env, stdout=f, stderr=f)
        elapsed = time.time() - t0

        with lock:
            counters['done'] += 1
            total = counters['total']
            status = 'DONE ' if ret.returncode == 0 else 'FAIL '
            print(f'  [GPU {gpu_id}] {status} {fold_tag}  '
                  f'({elapsed/60:.1f} min)  '
                  f'[{counters["done"]}/{total}]')

        job_queue.task_done()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, nargs='+',
                        default=list(range(8)),
                        help='GPU IDs to use (default: 0..7)')
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_BASE, exist_ok=True)

    job_queue = build_job_queue()
    total = job_queue.qsize()
    print(f'Total jobs: {total}  |  GPUs: {args.gpus}')
    print(f'Logs  → {LOG_DIR}')
    print(f'Ckpts → {SAVE_BASE}')
    print()

    lock = threading.Lock()
    counters = {'done': 0, 'total': total}

    threads = []
    for gpu_id in args.gpus:
        t = threading.Thread(
            target=gpu_worker,
            args=(gpu_id, job_queue, lock, counters),
            daemon=True,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print()
    print('=' * 60)
    print(f'All {total} jobs finished. Collecting results...')
    print('=' * 60)

    collect_cmd = (
        f'{PYTHON} collect_results.py '
        f'--ckpt_dir {SAVE_BASE} '
        f'--dataset FedISIC '
        f'--methods zeroshot fedavg_fullft promptfl fedotp fedapt '
        f'fedclip facmic clipadapter '
        f'fedavglora fedsalora ffalora '
        f'lppp bitfit lastkblocks '
        f'--n_folds {N_CLIENTS} '
        f'--out results_isic.md'
    )
    subprocess.run(collect_cmd.split())


if __name__ == '__main__':
    main()
