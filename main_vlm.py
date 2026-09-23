#!/usr/bin/env python3
"""
Main training script for VLM federated experiments.

Supported algorithms: zeroshot_vlm, fedavg_vlm, fedavglora_vlm,
                      fedsalora_vlm, ffalora_vlm

Example:
    # Zero-shot evaluation
    python main_vlm.py --alg zeroshot_vlm

    # FedLoRA training (200 rounds)
    python main_vlm.py --alg fedavglora_vlm --iters 200 --lr 2e-4 --lora_r 8

    # Resume from checkpoint
    python main_vlm.py --alg fedavglora_vlm --resume

    # Custom model path
    python main_vlm.py --alg fedavglora_vlm \
        --model_name /path/to/llava-med \
        --root_dir /data/zlh/datasets/
"""

import argparse
import concurrent.futures
import os
import sys
import numpy as np
import torch

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

from alg.algs_vlm import get_vlm_algorithm
from datautil.prepare_data_vlm import fed_slake_vlm, N_VLM_CLIENTS, CLIENT_NAMES
from util.evalandprint_vlm import (
    evalandprint_vlm, load_vlm_resume, load_vlm_checkpoint,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Federated VLM (LLaVA-Med) experiments')
    # Algorithm & model
    p.add_argument('--alg', type=str, default='fedavglora_vlm',
                   choices=['zeroshot_vlm', 'fedavg_vlm', 'fedavglora_vlm',
                            'fedsalora_vlm', 'ffalora_vlm', 'promptfl_vlm',
                            'fedpeptao_vlm', 'bitfit_vlm', 'llmadapter_vlm',
                            'feddat_vlm', 'surgicalft_vlm', 'fedselect_vlm'])
    p.add_argument('--model_name', type=str,
                   default='/data/zlh/models/llava-med-v1.5-mistral-7b',
                   help='HuggingFace model ID or local path')
    # Data
    p.add_argument('--root_dir', type=str,
                   default='/data/zlh/datasets/',
                   help='Root directory containing SLAKE/ and VQA-RAD/')
    p.add_argument('--save_path', type=str, default='./VLM_v3/',
                   help='Directory to save checkpoints and logs')
    # Training
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--batch', type=int, default=16,
                   help='Batch size per client')
    p.add_argument('--iters', type=int, default=200,
                   help='Total communication rounds')
    p.add_argument('--wk_iters', type=int, default=0,
                   help='Legacy alias: only 0 (full epoch) is supported; use --local_epochs')
    p.add_argument('--local_epochs', type=int, default=1,
                   help='Complete local epochs per communication round')
    p.add_argument('--eval_every', type=int, default=5,
                   help='Evaluate every N rounds')
    # LoRA
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=float, default=16.0)
    # PromptFL
    p.add_argument('--n_prompt', type=int, default=16,
                   help='Number of learnable prefix-prompt tokens (promptfl_vlm only)')
    # FedPepTAO
    p.add_argument('--n_prefix_tokens', type=int, default=20,
                   help='Number of prefix KV tokens per layer (fedpeptao_vlm only)')
    p.add_argument('--prompt_layer_list', type=int, nargs='+', default=None,
                   help='Layer indices for global aggregation in FedPepTAO '
                        '(default: all layers — no local personalization)')
    # LLM-Adapters / FedDAT
    p.add_argument('--adapter_size', type=int, default=64,
                   help='Bottleneck dimension r for series adapters (llmadapter_vlm / feddat_vlm)')
    # FedDAT MKD coefficients
    p.add_argument('--dat_alpha', type=float, default=0.5,
                   help='KL weight for As update: L_s = CE + dat_alpha*KL(As‖DAT)')
    p.add_argument('--dat_beta',  type=float, default=0.5,
                   help='KL weight for Ac update: L_DAT = CE + dat_beta*KL(DAT‖As)')
    # FedSelect
    p.add_argument('--fedselect_frac', type=float, default=0.25,
                   help='Fraction of LLM decoder layers selected per client per round '
                        '(fedselect_vlm only; default 0.25 = 8/32 for Mistral-7B)')
    p.add_argument('--fedselect_probe', type=int, default=2,
                   help='Number of mini-batches for gradient probe in FedSelect '
                        '(fedselect_vlm only; default 2)')
    # Surgical FT
    p.add_argument('--surgical_n_layers', type=int, default=8,
                   help='Number of LLM decoder layers to unfreeze from the front '
                        '(surgicalft_vlm only; paper: first-block layers best for '
                        'input-level domain shifts)')
    # Other
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--fp16', action='store_true', default=True)
    p.add_argument('--gradient_checkpointing', action='store_true', default=True,
                   help='启用梯度检查点节省激活值显存（训练慢~30%%，节省~1.5GB）')
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--patience', type=int, default=8,
                   help='Early stopping patience: #evals with no val improvement (0 = disabled)')
    p.add_argument('--min_train_rounds', type=int, default=50,
                   help='Minimum completed rounds before early stopping is allowed')
    p.add_argument('--min_delta', type=float, default=0.001,
                   help='Min val-acc gain to count as an improvement (early stopping)')
    p.add_argument('--resume', action='store_true',
                   help='Resume from last checkpoint if available')
    p.add_argument('--max_new_tokens', type=int, default=32,
                   help='Max tokens to generate during evaluation')
    args = p.parse_args(argv)
    if args.wk_iters != 0:
        p.error('--wk_iters step caps are no longer supported; use --local_epochs 1')
    if args.local_epochs < 1 or args.batch < 1 or args.iters < 1 or args.eval_every < 1:
        p.error('epochs, batch, rounds and eval_every must be positive')
    if args.min_delta < 0 or args.patience < 0 or args.min_train_rounds < 0:
        p.error('early-stopping settings must be non-negative')
    return args


def main():
    args = parse_args()

    # ── setup ──────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)

    args.n_clients = N_VLM_CLIENTS

    if args.alg == 'promptfl_vlm':
        ckpt_name = f'{args.alg}_n{args.n_prompt}_seed{args.seed}.pth'
    elif args.alg == 'fedpeptao_vlm':
        pll = args.prompt_layer_list
        g_tag = '' if pll is None else f'_g{len(pll)}'
        ckpt_name = f'{args.alg}_p{args.n_prefix_tokens}{g_tag}_seed{args.seed}.pth'
    elif args.alg == 'bitfit_vlm':
        ckpt_name = f'{args.alg}_seed{args.seed}.pth'
    elif args.alg == 'llmadapter_vlm':
        ckpt_name = f'{args.alg}_a{args.adapter_size}_seed{args.seed}.pth'
    elif args.alg == 'feddat_vlm':
        ckpt_name = f'{args.alg}_a{args.adapter_size}_seed{args.seed}.pth'
    elif args.alg == 'surgicalft_vlm':
        ckpt_name = f'{args.alg}_l{args.surgical_n_layers}_seed{args.seed}.pth'
    elif args.alg == 'fedselect_vlm':
        frac_pct = int(args.fedselect_frac * 100)
        ckpt_name = f'{args.alg}_f{frac_pct}_seed{args.seed}.pth'
    else:
        ckpt_name = f'{args.alg}_r{args.lora_r}_seed{args.seed}.pth'
    save_path = os.path.join(args.save_path, ckpt_name)

    print('=' * 70)
    print(f'Algorithm : {args.alg}')
    print(f'Model     : {args.model_name}')
    print(f'Rounds    : {args.iters}   LR: {args.lr}')
    if args.alg == 'promptfl_vlm':
        print(f'n_prompt  : {args.n_prompt}')
    elif args.alg == 'fedpeptao_vlm':
        print(f'n_prefix  : {args.n_prefix_tokens}')
        pll = args.prompt_layer_list
        print(f'layer_list: {"all" if pll is None else pll}')
    elif args.alg == 'bitfit_vlm':
        print(f'BitFit    : connector (all) + LLM biases')
    elif args.alg == 'llmadapter_vlm':
        print(f'adapter_r : {args.adapter_size}')
    elif args.alg == 'feddat_vlm':
        print(f'adapter_r : {args.adapter_size}  α={args.dat_alpha}  β={args.dat_beta}')
    elif args.alg == 'surgicalft_vlm':
        print(f'surgical_n: {args.surgical_n_layers} layers (layers 0–{args.surgical_n_layers-1})')
    elif args.alg == 'fedselect_vlm':
        n_total = 32  # Mistral-7B
        n_sel = max(1, int(args.fedselect_frac * n_total))
        print(f'select_frac: {args.fedselect_frac:.2f}  → top-{n_sel}/{n_total} layers/client/round')
        print(f'probe_batches: {args.fedselect_probe}')
    else:
        print(f'LoRA r/α  : {args.lora_r} / {args.lora_alpha}')
    print(f'Save path : {save_path}')
    print('=' * 70)

    # ── data ───────────────────────────────────────────────────────────
    print('\nLoading data…')
    train_loaders, val_loaders, test_loaders = fed_slake_vlm(args)
    print(f'VQA-RAD unseen loader: {len(args.unseen_data.dataset)} samples')
    for cid, name in enumerate(CLIENT_NAMES):
        print(f'  C{cid} ({name}): '
              f'train={len(train_loaders[cid].dataset)} '
              f'val={len(val_loaders[cid].dataset)} '
              f'test={len(test_loaders[cid].dataset)}')

    # ── algorithm ──────────────────────────────────────────────────────
    print(f'\nInitialising {args.alg}…')
    AlgClass = get_vlm_algorithm(args.alg)
    algclass = AlgClass(args)

    # ── resume ─────────────────────────────────────────────────────────
    start_iter = 0
    best_val_mean = None
    best_tacc = {i: 0.0 for i in range(args.n_clients)}
    best_no_improve = 0
    best_changed = False

    if args.resume:
        resumed = load_vlm_resume(algclass, save_path)
        if resumed is not None:
            start_iter = resumed['start_iter']
            best_val_mean = resumed.get('best_val_mean')
            best_no_improve = resumed.get('best_no_improve', 0)
            best_tacc = resumed.get('best_tacc', best_tacc)
            print(f'[resume] continuing at round {start_iter + 1}')
        else:
            print('[resume] no checkpoint found, starting fresh')

    # ── zero-shot eval (no training loop) ────────────────────────────
    if args.alg == 'zeroshot_vlm':
        print('\n--- Zero-shot evaluation ---')
        server_accs, client_accs = [], []
        for cid in range(args.n_clients):
            _, acc = algclass.server_eval(test_loaders[cid])
            server_accs.append(acc)
            client_accs.append(acc)
            print(f'  C{cid}: {acc:.4f}')
        _, au = algclass.server_eval(args.unseen_data)
        ag = float(np.mean(server_accs))
        ap = float(np.mean(client_accs))
        o_bar = float(np.mean([ag, ap, au]))
        print(f'\nA_G={ag:.4f}  A_P={ap:.4f}  A_U={au:.4f}  O={o_bar:.4f}')
        _write_result(
            args, save_path, ag, ap, au, o_bar, best_round=0,
            efficiency=algclass.efficiency_snapshot())
        return

    # ── training loop ──────────────────────────────────────────────────
    print(f'\nStarting training (rounds {start_iter + 1} → {args.iters})…')
    stopped_round = start_iter
    for a_iter in range(start_iter, args.iters):
        print(f'\n─── Round {a_iter + 1}/{args.iters} ───')

        # 每客户端完整遍历一次本地数据；GPU锁保证线程安全。
        client_losses = _parallel_train_round(
            algclass, train_loaders, a_iter,
            args.n_clients, args.local_epochs,
        )
        for cid in range(args.n_clients):
            print(f'  C{cid} (GPU{cid % algclass.n_gpus}) '
                  f'loss: {client_losses.get(cid, float("nan")):.4f}')

        # log per-round mean training loss (for the loss curve)
        _log_train_loss(save_path, a_iter, client_losses, args.n_clients)

        # Server aggregation
        algclass.server_aggre()
        stopped_round = a_iter + 1

        # Periodic evaluation
        if (a_iter + 1) % args.eval_every == 0 or (a_iter + 1) == args.iters:
            print(f'\n[Eval @ round {a_iter + 1}]')
            (best_val_mean, best_tacc, best_changed,
             best_no_improve, _, should_stop) = evalandprint_vlm(
                args, algclass, train_loaders, val_loaders, test_loaders,
                save_path, best_val_mean, best_tacc, a_iter,
                best_changed, best_no_improve,
            )
            if should_stop:
                print('Early stopping triggered.')
                break

    # ── load best checkpoint and report final metrics ──────────────────
    _plot_loss_curve(save_path, args.alg)

    print('\n' + '=' * 70)
    print('Final results from best checkpoint:')
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location='cpu', weights_only=False)
        ag = ckpt.get('A_G', 0.0)
        ap = ckpt.get('A_P', 0.0)
        au = ckpt.get('A_U', 0.0)
        o_bar = ckpt.get('O_bar', 0.0)
        best_round = ckpt.get(
            'best_round', int(ckpt.get('best_epoch', -1)) + 1)
        g_val = ckpt.get('G_val')
        p_val = ckpt.get('P_val')
        x_val = ckpt.get('X_val', ckpt.get('best_val_mean'))
        efficiency = algclass.efficiency_snapshot()
        print(f'Best round: {best_round}')
    else:
        ag = ap = au = o_bar = 0.0
        best_round = 0
        g_val = p_val = x_val = None
        efficiency = algclass.efficiency_snapshot()
        print('(no checkpoint found)')

    print(f'A_G={ag:.4f}  A_P={ap:.4f}  A_U={au:.4f}  O={o_bar:.4f}')
    _write_result(
        args, save_path, ag, ap, au, o_bar, best_round=best_round,
        efficiency=efficiency, g_val=g_val, p_val=p_val, x_val=x_val,
        stopped_round=stopped_round)
    print('=' * 70)


def _parallel_train_round(algclass, train_loaders, a_iter, n_clients, local_epochs=1):
    """并行训练所有客户端，每客户端分配固定 GPU（cid % n_gpus）。

    GPU 锁保证同一张卡不被两个线程同时使用；不同卡真正并行。
    返回 {cid: avg_loss} 字典。
    """
    def _train_one(cid):
        gpu_id = cid % algclass.n_gpus
        if local_epochs != 1:
            raise ValueError('the VLM benchmark requires exactly one local epoch')
        loss, _ = algclass.client_train(cid, train_loaders[cid], a_iter, gpu_id,
                                        local_steps=None)
        return cid, float(loss)

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_clients) as ex:
        futures = {ex.submit(_train_one, cid): cid for cid in range(n_clients)}
        for fut in concurrent.futures.as_completed(futures):
            try:
                cid, avg_loss = fut.result()
                results[cid] = avg_loss
            except Exception as e:
                cid = futures[fut]
                raise RuntimeError(f'C{cid} training failed; round cannot be aggregated') from e
    return results


def _log_train_loss(save_path, a_iter, client_losses, n_clients):
    """Append per-round mean training loss to {alg}..._loss.csv (drives the curve)."""
    import csv as _csv
    vals = [client_losses.get(c, float('nan')) for c in range(n_clients)]
    finite = [v for v in vals if v == v]   # drop NaN
    mean_loss = float(np.mean(finite)) if finite else float('nan')
    loss_csv = save_path.replace('.pth', '_loss.csv')
    write_header = not os.path.exists(loss_csv)
    with open(loss_csv, 'a', newline='') as f:
        w = _csv.writer(f)
        if write_header:
            w.writerow(['round', 'train_loss_mean'] +
                       [f'C{c}_loss' for c in range(n_clients)])
        w.writerow([a_iter + 1, f'{mean_loss:.6f}'] + [f'{v:.6f}' for v in vals])


def _plot_loss_curve(save_path, alg):
    """Plot the training-loss CSV beside its checkpoint."""
    loss_csv = save_path.replace('.pth', '_loss.csv')
    if not os.path.exists(loss_csv):
        return
    try:
        import csv as _csv
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rounds, losses = [], []
        with open(loss_csv) as f:
            for row in _csv.DictReader(f):
                try:
                    rounds.append(int(row['round']))
                    losses.append(float(row['train_loss_mean']))
                except (ValueError, KeyError):
                    continue
        if not rounds:
            return
        plt.figure(figsize=(7, 4))
        plt.plot(rounds, losses, marker='o', ms=3, lw=1.3)
        plt.xlabel('Round')
        plt.ylabel('Train loss (mean over clients)')
        plt.title(f'{alg} — training loss')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        png = loss_csv.replace('.csv', '.png')
        plt.savefig(png, dpi=120)
        plt.close()
        print(f'Loss curve saved → {png}')
    except Exception as e:
        print(f'[plot] warn: {e}')


def _format_bytes(n_bytes):
    value = float(n_bytes)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024.0 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024.0


def _format_params(n_params):
    return f'{n_params / 1e6:.2f}M'


def _write_result(args, save_path, ag, ap, au, o_bar, best_round,
                  efficiency, g_val=None, p_val=None, x_val=None, stopped_round=0):
    txt_path = save_path.replace('.pth', '_result.txt')
    trainable = int(efficiency.get('trainable_params', 0))
    total = int(efficiency.get('total_params', 0))
    global_params = int(efficiency.get('global_params', 0))
    private_params = int(efficiency.get('private_params', 0))
    percentage = 100.0 * trainable / total if total else 0.0
    complete = bool(efficiency.get('complete', True))
    peaks = [int(v) for v in efficiency.get('client_peak_memory_bytes', [])]

    with open(txt_path, 'w') as f:
        f.write('Fed-SLAKE VLM Experiment Result\n')
        f.write('=' * 60 + '\n')
        f.write(f'Algorithm : {args.alg}\n')
        f.write(f'Model     : {args.model_name}\n')
        if args.alg == 'promptfl_vlm':
            f.write(f'n_prompt  : {args.n_prompt}\n')
        elif args.alg == 'fedpeptao_vlm':
            f.write(f'n_prefix  : {args.n_prefix_tokens}\n')
            pll = args.prompt_layer_list
            f.write(f'layer_list: {"all" if pll is None else pll}\n')
        elif args.alg == 'bitfit_vlm':
            f.write('BitFit    : connector (all) + LLM biases\n')
        elif args.alg == 'llmadapter_vlm':
            f.write(f'adapter_r : {args.adapter_size}\n')
        elif args.alg == 'feddat_vlm':
            f.write(f'adapter_r : {args.adapter_size}\n')
            f.write(f'dat_alpha : {args.dat_alpha}\n')
            f.write(f'dat_beta  : {args.dat_beta}\n')
        elif args.alg == 'surgicalft_vlm':
            f.write(f'surgical_n_layers: {args.surgical_n_layers}\n')
        elif args.alg == 'fedselect_vlm':
            f.write(f'fedselect_frac : {args.fedselect_frac}\n')
            f.write(f'fedselect_probe: {args.fedselect_probe}\n')
        else:
            f.write(f'LoRA r    : {args.lora_r}\n')
        f.write(f'wk_iters  : {args.wk_iters}\n')
        f.write(f'iters     : {args.iters}\n')
        f.write(f'Seed      : {args.seed}\n')
        f.write(f'Best round: {best_round}\n')
        f.write(f'Actual training rounds: {stopped_round}\n')
        f.write(f'Batch size: {args.batch}\n')
        f.write(f'Local epochs: {getattr(args, "local_epochs", 1)}\n')
        f.write('SLAKE languages: all (English and Chinese); U: fixed VQA-RAD\n')
        f.write('P timing: after aggregation/broadcast, retaining private parameters\n')
        if all(value is not None for value in (g_val, p_val, x_val)):
            f.write(f'G_val     : {g_val:.4f}\n')
            f.write(f'P_val     : {p_val:.4f}\n')
            f.write(f'X_val     : {x_val:.4f}\n')
        f.write('\n')
        f.write(f'A_G (global SLAKE test):   {ag:.4f}\n')
        f.write(f'A_P (personalized SLAKE):  {ap:.4f}\n')
        f.write(f'A_U (unseen VQA-RAD):      {au:.4f}\n')
        f.write(f'O   (overall):             {o_bar:.4f}\n\n')
        f.write(f'Params (trainable):        {_format_params(trainable)} '
                f'({percentage:.2f}%)\n')
        f.write(f'Params (global):           {_format_params(global_params)}\n')
        f.write(f'Params (private/client):   {_format_params(private_params)}\n')
        if complete:
            upload = int(efficiency.get('upload_bytes', 0))
            download = int(efficiency.get('download_bytes', 0))
            communication = int(efficiency.get(
                'communication_bytes', upload + download))
            f.write(f'Comm. upload:              {_format_bytes(upload)}\n')
            f.write(f'Comm. download:            {_format_bytes(download)}\n')
            f.write(f'Comm. total:               {_format_bytes(communication)}\n')
            f.write(f'Comm. evaluation upload:   {_format_bytes(efficiency.get("evaluation_upload_bytes", 0))}\n')
        else:
            f.write('Comm.:                     unavailable (legacy resume)\n')
        peak = int(efficiency.get('peak_memory_bytes', max(peaks, default=0)))
        f.write(f'Memory peak/client max:    {_format_bytes(peak)}\n')
        f.write('Comm. scope: estimated tensor bytes at actual dtype, upload + download '
                'through actual stop; includes FedSA B collection once per evaluation; '
                'excludes initial backbone distribution, centralized evaluation model '
                'dispatch, scalar metrics and transport overhead\n')
        f.write('Memory scope: maximum over clients of training-stage PyTorch peak '
                'allocated memory; excludes generation/evaluation and reserved cache\n')
        if peaks:
            formatted = ', '.join(
                f'C{i}={_format_bytes(value)}' for i, value in enumerate(peaks))
            f.write(f'Memory peak/client:        {formatted}\n')
    print(f'Result saved → {txt_path}')


if __name__ == '__main__':
    main()
