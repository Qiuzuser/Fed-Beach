#!/usr/bin/env python3
"""Plot train/val loss & accuracy curves from per-experiment metrics CSV.

CSV files are produced by util/clip/evaluation.py at:
    {save_path}/{alg}_{model}_unseen{N}_seed{S}_metrics.csv

Usage:
    # Plot one experiment
    python tools/clip/plot_curves.py CLIP_v3/ISIC/fedavg_biomedclip_unseen0_seed0_metrics.csv

    # Plot all experiments of an algorithm (6 folds in one figure)
    python tools/clip/plot_curves.py --alg fedavg --save_dir CLIP_v3/ISIC

    # Plot every CSV under save_dir individually
    python tools/clip/plot_curves.py --all --save_dir CLIP_v3/ISIC
"""
import argparse
import csv
import glob
import os
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


EFFICIENCY_FIELDS = (
    'deployed_trainable_params', 'deployed_total_params',
    'deployed_trainable_percentage', 'trainable_params', 'total_params',
    'trainable_percentage', 'cumulative_upload_bytes',
    'cumulative_download_bytes', 'cumulative_communication_bytes',
    'upload_bytes', 'download_bytes', 'communication_bytes',
    'peak_memory_bytes',
)
CLIENT_EFFICIENCY_RE = re.compile(
    r'^(?:trainable_params|total_params|trainable_percentage|peak_memory)_C\d+'
    r'(?:_bytes)?$')


def _first(row, *names):
    for name in names:
        value = row.get(name)
        if value not in (None, ''):
            return value
    return None


def read_csv(path):
    rounds, tr_loss, tr_acc, va_loss, va_acc = [], [], [], [], []
    g_val, p_val, x_val = [], [], []
    a_g, a_p, a_u, o_bar, is_best = [], [], [], [], []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        efficiency_fields = tuple(dict.fromkeys([
            *EFFICIENCY_FIELDS,
            *(field for field in (reader.fieldnames or [])
              if CLIENT_EFFICIENCY_RE.match(field)),
        ]))
        efficiency = {field: [] for field in efficiency_fields}
        for row in reader:
            try:
                rounds.append(int(row['round']))
            except (KeyError, TypeError, ValueError):
                continue
            tr_loss.append(_f(row.get('train_loss_mean')))
            tr_acc.append(_f(row.get('train_acc_mean')))
            va_loss.append(_f(row.get('val_loss_mean')))
            va_acc.append(_f(_first(row, 'val_acc_mean', 'X_val')))
            g_val.append(_f(_first(row, 'G_val', 'best_G_val')))
            p_val.append(_f(_first(row, 'P_val', 'best_P_val')))
            x_val.append(_f(_first(row, 'X_val', 'best_X_val',
                                   'val_acc_mean')))
            a_g.append(_f(row.get('A_G')))
            a_p.append(_f(row.get('A_P')))
            a_u.append(_f(row.get('A_U')))
            o_bar.append(_f(_first(row, 'O_bar', 'O')))
            is_best.append(_f(row.get('is_best')))
            for field in efficiency_fields:
                efficiency[field].append(_f(row.get(field)))
    return {
        'rounds': rounds,
        'train_loss': tr_loss, 'train_acc': tr_acc,
        'val_loss': va_loss, 'val_acc': va_acc,
        'G_val': g_val, 'P_val': p_val, 'X_val': x_val,
        'A_G': a_g, 'A_P': a_p, 'A_U': a_u, 'O_bar': o_bar,
        'is_best': is_best,
        'best_rounds': [
            round_num for round_num, marker in zip(rounds, is_best)
            if marker == 1.0
        ],
        **efficiency,
    }


def _f(x):
    if x is None or x == '':
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def plot_single(csv_path, out_path=None):
    data = read_csv(csv_path)
    if not data['rounds']:
        print(f'[skip] empty csv: {csv_path}')
        return
    if out_path is None:
        path = Path(csv_path)
        stem = path.stem.removesuffix('_metrics')
        out_path = str(path.with_name(stem + '_curves.png'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(data['rounds'], data['train_loss'], label='Train loss', color='tab:blue')
    ax.plot(data['rounds'], data['val_loss'], label='Val loss', color='tab:orange')
    ax.set_xlabel('Round')
    ax.set_ylabel('Loss')
    ax.set_title('Loss')
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(data['rounds'], data['train_acc'], label='Train BAcc', color='tab:blue')
    ax.plot(data['rounds'], data['val_acc'], label='Val BAcc', color='tab:orange')
    # mark best-epoch points (each metric may be missing on some best rounds,
    # e.g. older runs did not record A_P; filter per metric to keep lengths matched)
    def _xy(metric):
        rs, vs = [], []
        for r, v in zip(data['rounds'], data[metric]):
            if v is not None:
                rs.append(r); vs.append(v)
        return rs, vs

    ag_r, ag_v = _xy('A_G')
    ap_r, ap_v = _xy('A_P')
    au_r, au_v = _xy('A_U')
    o_r, o_v = _xy('O_bar')
    if ag_r:
        ax.scatter(ag_r, ag_v, label='A_G', color='tab:green', s=18, marker='o')
    if ap_r:
        ax.scatter(ap_r, ap_v, label='A_P', color='tab:red', s=18, marker='s')
    if au_r:
        ax.scatter(au_r, au_v, label='A_U', color='tab:purple', s=18, marker='^')
    if o_r:
        ax.scatter(o_r, o_v, label='O', color='tab:brown', s=18, marker='D')
    ax.set_xlabel('Round')
    ax.set_ylabel('Balanced accuracy')
    ax.set_title('Accuracy')
    ax.grid(alpha=0.3)
    ax.legend()

    fig.suptitle(os.path.basename(csv_path).replace('_metrics.csv', ''))
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f'[ok] {out_path}')


def plot_alg(save_dir, alg, out_path=None):
    """Overlay all unseen-fold val curves of one algorithm."""
    pattern = os.path.join(save_dir, f'{alg}_*_unseen*_seed*_metrics.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        print(f'[skip] no csv matched: {pattern}')
        return
    if out_path is None:
        out_path = os.path.join(save_dir, f'{alg}_all_folds_curves.png')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    cmap = plt.cm.tab10
    for i, fpath in enumerate(files):
        data = read_csv(fpath)
        if not data['rounds']:
            continue
        label = os.path.basename(fpath).split('_unseen')[1].split('_')[0]
        color = cmap(i % 10)
        axes[0].plot(data['rounds'], data['val_loss'], label=f'unseen{label}', color=color)
        axes[1].plot(data['rounds'], data['val_acc'], label=f'unseen{label}', color=color)

    for ax, ylabel, title in [(axes[0], 'Val loss', 'Val loss across folds'),
                              (axes[1], 'Val BAcc', 'Val accuracy across folds')]:
        ax.set_xlabel('Round')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f'{alg} (all folds)')
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f'[ok] {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', nargs='?', help='single metrics csv to plot')
    parser.add_argument('--alg', help='plot all folds of one algorithm')
    parser.add_argument('--save_dir', default='./CLIP_v3/ISIC/',
                        help='directory holding *_metrics.csv (default: CLIP_v3/ISIC)')
    parser.add_argument('--all', action='store_true',
                        help='plot every csv under save_dir individually')
    parser.add_argument('-o', '--out', help='output png path (single-csv mode)')
    args = parser.parse_args()

    if args.csv:
        plot_single(args.csv, args.out)
        return
    if args.alg:
        plot_alg(args.save_dir, args.alg, args.out)
        return
    if args.all:
        for fp in sorted(glob.glob(os.path.join(args.save_dir, '*.csv'))):
            plot_single(fp)
        return
    parser.print_help()
    sys.exit(1)


if __name__ == '__main__':
    main()
