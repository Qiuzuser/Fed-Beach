#!/usr/bin/env python3
"""Reconstruct *_metrics.csv from existing logs_isic/*.log files.

Useful for experiments that finished before util/evalandprint.py started
writing CSVs. Each log corresponds to a single (alg, model, unseen_fold,
seed) run; we parse the per-round Train/Val Loss/BAcc lines and the
A_G/A_P/A_U/O_bar lines printed on best-improving rounds.

Usage:
    # Parse one log
    python tools/log_to_metrics_csv.py logs_isic/bitfit_unseen0.log \
        --alg bitfit --model biomedclip_bitfit --unseen 0

    # Auto-parse all known logs and write CSVs into cks_isic/
    python tools/log_to_metrics_csv.py --auto --logs_dir logs_isic --save_dir cks_isic
"""
import argparse
import csv
import glob
import os
import re
import sys


ITER_RE = re.compile(r'---\s*Iteration\s+(\d+)\s*/\s*\d+\s*---')
TRAIN_RE = re.compile(r'Site-\d+\s*\|\s*Train Loss:\s*([\d.]+)\s*\|\s*Train BAcc:\s*([\d.]+)')
VAL_RE = re.compile(r'Site-\d+\s*\|\s*Val Loss:\s*([\d.]+)\s*\|\s*Val BAcc:\s*([\d.]+)')
# Only match the lines emitted by evalandprint on a best round (they always
# carry a parenthesised qualifier), so the final per-run summary line
# "A_G: ... | A_P: ... | A_U: ... | O: ..." is ignored.
AG_RE = re.compile(r'A_G \(server model[^)]*\):\s*([\d.]+)')
AU_RE = re.compile(r'A_U \(server model[^)]*\):\s*([\d.]+)')
OBAR_RE = re.compile(r'O_bar \(mean of[^)]*\):\s*([\d.]+)')
TEST_AP_RE = re.compile(r'Test site-\d+\s*\|\s*Epoch:\d+\s*\|\s*Test BAcc \(A_P\):\s*([\d.]+)')


def parse_log(path):
    """Yield dicts, one per evaluation round."""
    cur_iter = None
    tr_losses, tr_accs = [], []
    va_losses, va_accs = [], []
    test_aps = []
    ag = au = obar = None
    seen_eval = False

    rows = []

    def flush(round_idx):
        # Emit row only if some metrics were collected for this round.
        if not tr_losses and not va_losses:
            return
        row = {
            'round': round_idx,
            'train_loss_mean': mean(tr_losses),
            'train_acc_mean': mean(tr_accs),
            'val_loss_mean': mean(va_losses),
            'val_acc_mean': mean(va_accs),
            'is_best': 1 if (ag is not None or obar is not None) else 0,
            'A_G': ag if ag is not None else '',
            'A_P': mean(test_aps) if test_aps else '',
            'A_U': au if au is not None else '',
            'O_bar': obar if obar is not None else '',
        }
        rows.append(row)

    with open(path, 'r', errors='ignore') as f:
        for line in f:
            m = ITER_RE.search(line)
            if m:
                # New iteration begins -- flush the previous round's eval.
                if seen_eval:
                    flush(cur_iter - 1)  # CSV uses 0-indexed a_iter
                cur_iter = int(m.group(1))
                tr_losses.clear(); tr_accs.clear()
                va_losses.clear(); va_accs.clear()
                test_aps.clear()
                ag = au = obar = None
                seen_eval = False
                continue
            m = TRAIN_RE.search(line)
            if m:
                tr_losses.append(float(m.group(1)))
                tr_accs.append(float(m.group(2)))
                seen_eval = True
                continue
            m = VAL_RE.search(line)
            if m:
                va_losses.append(float(m.group(1)))
                va_accs.append(float(m.group(2)))
                seen_eval = True
                continue
            m = TEST_AP_RE.search(line)
            if m:
                test_aps.append(float(m.group(1)))
                continue
            m = AG_RE.search(line)
            if m:
                ag = float(m.group(1))
                continue
            m = AU_RE.search(line)
            if m:
                au = float(m.group(1))
                continue
            m = OBAR_RE.search(line)
            if m:
                obar = float(m.group(1))
                continue

    # Flush last round
    if seen_eval and cur_iter is not None:
        flush(cur_iter - 1)
    return rows


def mean(xs):
    if not xs:
        return ''
    return f'{sum(xs)/len(xs):.6f}'


def write_csv(rows, out_path):
    if not rows:
        print(f'[skip] no rows parsed -> {out_path}')
        return
    fieldnames = ['round', 'train_loss_mean', 'train_acc_mean',
                  'val_loss_mean', 'val_acc_mean', 'is_best',
                  'A_G', 'A_P', 'A_U', 'O_bar']
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fieldnames})
    print(f'[ok] {len(rows)} rows -> {out_path}')


# Map alg -> model name used in the .pth/.csv filename (mirror benchmark script)
DEFAULT_MODEL = {
    'zeroshot': 'biomedclip_zeroshot',
    'fedavg': 'biomedclip',
    'promptfl': 'biomedclip_prompt',
    'fedapt': 'biomedclip_apt',
    'fedclip': 'biomedclip_fedclip',
    'facmic': 'biomedclip_facmic',
    'clipadapter': 'biomedclip_adapter',
    'fedavglora': 'biomedclip_lora',
    'fedsalora': 'biomedclip_lora',
    'ffalora': 'biomedclip_ffalora',
    'bitfit': 'biomedclip_bitfit',
    'lastkblocks': 'biomedclip_lastkblocks',
}


def auto_run(logs_dir, save_dir, seed=0):
    """Discover logs and produce CSVs alongside checkpoints in save_dir.

    When several logs map to the same target CSV (e.g. multiple re-runs of
    the same fold under different filenames), keep only the most recently
    modified one so the latest results win.
    """
    pattern = os.path.join(logs_dir, '*_unseen*.log')
    # First pass: bucket logs by target CSV path, picking the newest log per bucket.
    buckets = {}  # csv_path -> (mtime, log_path, alg, model, uid)
    for log_path in glob.glob(pattern):
        name = os.path.basename(log_path)
        stem = name[:-len('.log')]
        try:
            base, uid = stem.rsplit('_unseen', 1)
            uid_int = int(uid)
        except ValueError:
            continue
        alg = None
        for k in sorted(DEFAULT_MODEL.keys(), key=len, reverse=True):
            if base == k or base.startswith(k + '_'):
                alg = k
                break
        if alg is None:
            continue
        model = DEFAULT_MODEL[alg]
        csv_path = os.path.join(
            save_dir,
            f'{alg}_{model}_unseen{uid_int}_seed{seed}_metrics.csv'
        )
        mtime = os.path.getmtime(log_path)
        prev = buckets.get(csv_path)
        if prev is None or mtime > prev[0]:
            buckets[csv_path] = (mtime, log_path, alg, model, uid_int)

    found = 0
    for csv_path, (_mtime, log_path, alg, model, uid_int) in sorted(buckets.items()):
        rows = parse_log(log_path)
        print(f'[src] {os.path.basename(log_path)}')
        write_csv(rows, csv_path)
        found += 1
    print(f'[auto] processed {found} logs')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', nargs='?', help='single log file to parse')
    ap.add_argument('--alg')
    ap.add_argument('--model')
    ap.add_argument('--unseen', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_dir', default='cks_isic')
    ap.add_argument('--logs_dir', default='logs_isic')
    ap.add_argument('--auto', action='store_true', help='process all matching logs')
    args = ap.parse_args()

    if args.auto:
        auto_run(args.logs_dir, args.save_dir, args.seed)
        return
    if not args.log or args.alg is None or args.unseen is None:
        ap.print_help()
        sys.exit(1)
    model = args.model or DEFAULT_MODEL.get(args.alg, args.alg)
    rows = parse_log(args.log)
    out_path = os.path.join(
        args.save_dir,
        f'{args.alg}_{model}_unseen{args.unseen}_seed{args.seed}_metrics.csv'
    )
    write_csv(rows, out_path)


if __name__ == '__main__':
    main()
