import argparse
import glob
import os
import numpy as np
import torch


TAG_TO_ALG = {
    'zeroshot':      'zeroshot',
    'fedavg_fullft': 'fedavg',
    'promptfl':      'promptfl',
    'fedotp':        'fedotp',
    'fedapt':        'fedapt',
    'fedclip':       'fedclip',
    'facmic':        'facmic',
    'clipadapter':   'clipadapter',
    'fedavglora':    'fedavglora',
    'fedsalora':     'fedsalora',
    'ffalora':       'ffalora',
    'lppp':          'lppp',
    'bitfit':        'bitfit',
    'lastkblocks':   'lastkblocks',
}

METHOD_META = {
    'zeroshot':      ('Zero-shot CLIP',   'Baselines', '0%'),
    'fedavg_fullft': ('FedAvg + Full-FT', 'Baselines', '100%'),
    'promptfl':      ('PromptFL',          'Prompt',    '<0.01%'),
    'fedotp':        ('FedOTP',            'Prompt',    '<0.05%'),
    'fedapt':        ('FedAPT',            'Prompt',    '<0.05%'),
    'fedclip':       ('FedCLIP',           'Adapter',   '~0.4%'),
    'facmic':        ('FACMIC',            'Adapter',   '~0.5%'),
    'clipadapter':   ('CLIP-Adapter',      'Adapter',   '~0.3%'),
    'fedavglora':    ('FedAvg-LoRA',       'LoRA',      '0.1%-1%'),
    'fedsalora':     ('FedSA-LoRA',        'LoRA',      '0.1%-1%'),
    'ffalora':       ('FFA-LoRA',          'LoRA',      '0.05%-0.5%'),
    'lppp':          ('LP++',              'Selective', '<0.01%'),
    'bitfit':        ('BitFit (CLIP)',      'Selective', '~0.1%'),
    'lastkblocks':   ('Last-K Block FT',   'Selective', '5%-20%'),
}

GROUP_ORDER = ['Baselines', 'Prompt', 'Adapter', 'LoRA', 'Selective']


def find_ckpt(ckpt_dir, fold_tag, alg):
    pattern = os.path.join(ckpt_dir, fold_tag, '**', alg)
    matches = glob.glob(pattern, recursive=True)
    matches = [m for m in matches if os.path.isfile(m)]
    if matches:
        return sorted(matches)[-1]
    return None


def load_metrics(path):
    try:
        data = torch.load(path, map_location='cpu', weights_only=False)
        ag = data.get('A_G')
        ap = data.get('A_P')
        au = data.get('A_U')
        ob = data.get('O_bar')
        return ag, ap, au, ob
    except Exception as e:
        print(f'  Warning: failed to load {path}: {e}')
        return None, None, None, None


def avg_metrics(ckpt_dir, tag, alg, n_folds):
    """Load all folds for a method and return per-metric means."""
    ags, aps, aus, obs = [], [], [], []
    for fold in range(n_folds):
        fold_tag = f'{tag}_fold{fold}'
        ckpt = find_ckpt(ckpt_dir, fold_tag, alg)
        if ckpt is None:
            print(f'  [{fold_tag}] checkpoint not found — skipping fold')
            continue
        ag, ap, au, ob = load_metrics(ckpt)
        print(f'  [{fold_tag}] A_G={ag:.4f} A_P={ap:.4f} A_U={au:.4f} O={ob:.4f}'
              if None not in (ag, ap, au, ob) else f'  [{fold_tag}] incomplete metrics')
        if ag is not None:
            ags.append(float(ag))
        if ap is not None:
            aps.append(float(ap))
        if au is not None:
            aus.append(float(au))
        if ob is not None:
            obs.append(float(ob))

    mean_or_none = lambda lst: float(np.mean(lst)) if lst else None
    return mean_or_none(ags), mean_or_none(aps), mean_or_none(aus), mean_or_none(obs)


def fmt(v):
    if v is None:
        return 'N/A'
    try:
        return f'{float(v) * 100:.2f}'
    except Exception:
        return str(v)


def build_table(methods, ckpt_dir, dataset, n_folds):
    col_ag = f'{dataset}_A_G (%)'
    col_ap = f'{dataset}_A_P (%)'
    col_au = f'{dataset}_A_U (%)'
    col_ob = f'{dataset}_Ō (%)'

    rows_by_group = {g: [] for g in GROUP_ORDER}

    for tag in methods:
        alg = TAG_TO_ALG.get(tag, tag)
        display, group, params = METHOD_META.get(tag, (tag, 'Other', '?'))
        print(f'\n[{tag}] averaging over {n_folds} folds ...')
        ag, ap, au, ob = avg_metrics(ckpt_dir, tag, alg, n_folds)
        rows_by_group.setdefault(group, []).append(
            (display, params, ag, ap, au, ob))

    lines = []
    header = f'| Method | Params (%) | {col_ag} | {col_ap} | {col_au} | {col_ob} |'
    sep    =  '|--------|------------|' + '---------|' * 4
    lines.append(header)
    lines.append(sep)

    for group in GROUP_ORDER:
        rows = rows_by_group.get(group, [])
        if not rows:
            continue
        lines.append(f'| **{group}** | | | | | |')
        for display, params, ag, ap, au, ob in rows:
            lines.append(
                f'| {display} | {params} | {fmt(ag)} | {fmt(ap)} | {fmt(au)} | {fmt(ob)} |')

    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', type=str, default='./cks_isic/')
    parser.add_argument('--dataset',  type=str, default='FedISIC')
    parser.add_argument('--methods',  type=str, nargs='+',
                        default=list(TAG_TO_ALG.keys()))
    parser.add_argument('--n_folds',  type=int, default=5,
                        help='number of LOO folds (= number of clients)')
    parser.add_argument('--out',      type=str, default='results_isic.md')
    args = parser.parse_args()

    print(f'Collecting results from {args.ckpt_dir} ({args.n_folds}-fold LOO) ...')
    table = build_table(args.methods, args.ckpt_dir, args.dataset, args.n_folds)

    with open(args.out, 'w') as f:
        f.write(f'# {args.dataset} Benchmark Results ({args.n_folds}-fold LOO)\n\n')
        f.write(table)
        f.write('\n')

    print(f'\nResults written to {args.out}')
    print()
    print(table)


if __name__ == '__main__':
    main()
