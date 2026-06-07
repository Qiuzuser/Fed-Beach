#!/usr/bin/env python3
"""Plot train/val loss & accuracy curves from per-experiment metrics CSV.

CSV files are produced by util/evalandprint.py at:
    {save_path}/{alg}_{model}_unseen{N}_seed{S}_metrics.csv

Usage:
    # Plot one experiment
    python tools/plot_curves.py cks_isic/fedavg_biomedclip_unseen0_seed0_metrics.csv

    # Plot all experiments of an algorithm (6 folds in one figure)
    python tools/plot_curves.py --alg fedavg --save_dir cks_isic

    # Plot every CSV under save_dir individually
    python tools/plot_curves.py --all --save_dir cks_isic
"""
import argparse
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(path):
    rounds, tr_loss, tr_acc, va_loss, va_acc = [], [], [], [], []
    a_g, a_p, a_u, o_bar = [], [], [], []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rounds.append(int(row['round']))
            except (KeyError, ValueError):
                continue
            tr_loss.append(_f(row.get('train_loss_mean')))
            tr_acc.append(_f(row.get('train_acc_mean')))
            va_loss.append(_f(row.get('val_loss_mean')))
            va_acc.append(_f(row.get('val_acc_mean')))
            a_g.append(_f(row.get('A_G')))
            a_p.append(_f(row.get('A_P')))
            a_u.append(_f(row.get('A_U')))
            o_bar.append(_f(row.get('O_bar')))
    return {
        'rounds': rounds,
        'train_loss': tr_loss, 'train_acc': tr_acc,
        'val_loss': va_loss, 'val_acc': va_acc,
        'A_G': a_g, 'A_P': a_p, 'A_U': a_u, 'O_bar': o_bar,
    }


def _f(x):
    if x is None or x == '':
        return None
    try:
        return float(x)
    except ValueError:
        return None


def plot_single(csv_path, out_path=None):
    data = read_csv(csv_path)
    if not data['rounds']:
        print(f'[skip] empty csv: {csv_path}')
        return
    if out_path is None:
        out_path = csv_path.replace('_metrics.csv', '_curves.png')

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
    if ag_r:
        ax.scatter(ag_r, ag_v, label='A_G', color='tab:green', s=18, marker='o')
    if ap_r:
        ax.scatter(ap_r, ap_v, label='A_P', color='tab:red', s=18, marker='s')
    if au_r:
        ax.scatter(au_r, au_v, label='A_U', color='tab:purple', s=18, marker='^')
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
    parser.add_argument('--save_dir', default='cks_isic',
                        help='checkpoint dir holding *_metrics.csv (default: cks_isic)')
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
        for fp in sorted(glob.glob(os.path.join(args.save_dir, '*_metrics.csv'))):
            plot_single(fp)
        return
    parser.print_help()
    sys.exit(1)


if __name__ == '__main__':
    main()
