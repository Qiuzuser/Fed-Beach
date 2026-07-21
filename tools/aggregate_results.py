#!/usr/bin/env python3
"""Aggregate LOO single-fold results into Markdown + HTML tables.

Reads per-fold result files ({save_dir}/{alg}_{model}_unseen{N}_seed{S}_result.txt)
written by main_leave_one_out.py, or falls back to reading the last is_best=1 row
from the corresponding _metrics.csv if the .txt is absent.

Safe to call repeatedly while training is in progress; overwrites the outputs.

Usage:
    # ISIC
    python tools/aggregate_results.py --save_dir ./CLIP/ISIC/ --md_out results_isic.md --html_out results_isic.html
    # GDR
    python tools/aggregate_results.py --save_dir ./CLIP/GDR/  --md_out results_gdr.md  --html_out results_gdr.html
"""
import argparse
import csv
import os
import re
from statistics import mean, pstdev

# ── Method registry ───────────────────────────────────────────────────────────
# (alg, model, display_name, params, group)
# alg=None means method is not yet implemented — always shows '-'
METHOD_ORDER = [
    ('zeroshot',    'biomedclip_zeroshot',    'Zero-shot CLIP',          '0%',          'Baselines'),
    ('fedavg',      'biomedclip',             'FedAvg + Full-FT',        '100%',        'Baselines'),
    ('promptfl',    'biomedclip_prompt',      'PromptFL',                '<0.01%',      'Prompt'),
    ('fedpgp',      'biomedclip_fedpgp',      'FedPGP',                  '<0.05%',      'Prompt'),
    ('fedtpg',      'biomedclip_fedtpg',      'FedTPG',                  '<0.05%',      'Prompt'),
    ('fedclip',     'biomedclip_fedclip',     'FedCLIP',                 '~0.4%',       'Adapter'),
    ('fedmedclip',  'biomedclip_fedmedclip',  'FedMedCLIP',              '~0.5%',       'Adapter'),
    ('faaclip',     'biomedclip_faaclip',     'FAA-CLIP',                '~0.3%',       'Adapter'),
    ('fedavglora',  'biomedclip_lora',        'FedLoRA',                 '0.1%-1%',     'LoRA'),
    ('fedsalora',   'biomedclip_lora',        'FedSA-LoRA',              '0.1%-1%',     'LoRA'),
    ('ffalora',     'biomedclip_ffalora',     'FFA-LoRA',                '0.05%-0.5%',  'LoRA'),
    ('lastkblocks', 'biomedclip_lastkblocks', 'Selective Layer FT',      '5%-20%',      'Selective'),
    ('fedselect',   'biomedclip_fedselect',   'FedSelect',               '~0.1%',       'Selective'),
    ('surgicalft',  'biomedclip_surgicalft',  'Surgical FT',             '5%-20%',      'Selective'),
]

GROUP_LABEL = {
    'Baselines': '— Baselines —',
    'Prompt':    '— Prompt —',
    'Adapter':   '— Adapter —',
    'LoRA':      '— LoRA —',
    'Selective': '— Selective —',
}

FLOAT_RE = re.compile(r'([-+]?\d*\.\d+|\d+)')


# ── Parsers ───────────────────────────────────────────────────────────────────

def _parse_result_txt(path):
    """Read metrics from a *_result.txt file (A_G / A_P / A_U / O lines)."""
    out = {'A_G': None, 'A_P': None, 'A_U': None, 'O_bar': None}
    try:
        with open(path) as f:
            for line in f:
                m = FLOAT_RE.search(line)
                if not m:
                    continue
                v = float(m.group(1))
                if line.startswith('A_G'):
                    out['A_G'] = v
                elif line.startswith('A_P'):
                    out['A_P'] = v
                elif line.startswith('A_U'):
                    out['A_U'] = v
                elif line.startswith('O '):
                    out['O_bar'] = v
    except FileNotFoundError:
        return None
    return out if out['A_G'] is not None else None


def _parse_metrics_csv(path):
    """Fallback: read the last is_best=1 row from a *_metrics.csv file."""
    best = None
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get('is_best', '0').strip() == '1':
                    try:
                        best = {
                            'A_G':    float(row['A_G']),
                            'A_P':    float(row['A_P']),
                            'A_U':    float(row['A_U']),
                            'O_bar':  float(row['O_bar']),
                        }
                    except (ValueError, KeyError):
                        pass
    except FileNotFoundError:
        return None
    return best


def collect(save_dir, seed):
    results = {}
    for alg, model, _, _, _ in METHOD_ORDER:
        if alg is None:
            results[(None, None)] = {}
            continue
        per_fold = {}
        for u in range(6):
            stem = f'{alg}_{model}_unseen{u}_seed{seed}'
            # Try _result.txt first, then _metrics.csv
            r = _parse_result_txt(os.path.join(save_dir, stem + '_result.txt'))
            if r is None:
                r = _parse_metrics_csv(os.path.join(save_dir, stem + '_metrics.csv'))
            if r is not None:
                per_fold[u] = r
        results[(alg, model)] = per_fold
    return results


# ── Formatting ────────────────────────────────────────────────────────────────

def fmt(v, digits=4):
    return f'{v:.{digits}f}' if v is not None else '-'


def cell_agg(xs):
    if not xs:
        return '-'
    if len(xs) == 1:
        return f'{xs[0]:.4f}'
    return f'{mean(xs):.4f}±{pstdev(xs):.4f}'


# ── Markdown builder ──────────────────────────────────────────────────────────

def build_markdown(results, title):
    lines = [f'# {title}', '']

    lines += ['## Single-fold results', '',
              '| Method | Unseen | A_G | A_P | A_U | O |',
              '|---|---:|---:|---:|---:|---:|']
    last_grp = None
    for alg, model, name, _, grp in METHOD_ORDER:
        if grp != last_grp:
            lines.append(f'| **{GROUP_LABEL[grp]}** | | | | | |')
            last_grp = grp
        fd = results.get((alg, model), {})
        for u in range(6):
            r = fd.get(u)
            if r is None:
                lines.append(f'| {name} | {u} | - | - | - | - |')
            else:
                lines.append(
                    f'| {name} | {u} | {fmt(r["A_G"])} | {fmt(r["A_P"])} '
                    f'| {fmt(r["A_U"])} | {fmt(r["O_bar"])} |')

    lines += ['', '## Per-method aggregated results (mean ± std over completed folds)', '',
              '| Method | Params | #Folds | A_G | A_P | A_U | O |',
              '|---|---|---:|---:|---:|---:|---:|']
    last_grp = None
    for alg, model, name, params, grp in METHOD_ORDER:
        if grp != last_grp:
            lines.append(f'| **{GROUP_LABEL[grp]}** | | | | | | |')
            last_grp = grp
        fd = results.get((alg, model), {})
        n = len(fd)
        if n == 0:
            lines.append(f'| {name} | {params} | 0/6 | - | - | - | - |')
        else:
            ag = [r['A_G']   for r in fd.values() if r.get('A_G')   is not None]
            ap = [r['A_P']   for r in fd.values() if r.get('A_P')   is not None]
            au = [r['A_U']   for r in fd.values() if r.get('A_U')   is not None]
            ob = [r['O_bar'] for r in fd.values() if r.get('O_bar') is not None]
            lines.append(
                f'| {name} | {params} | {n}/6 | {cell_agg(ag)} | {cell_agg(ap)} '
                f'| {cell_agg(au)} | {cell_agg(ob)} |')

    return '\n'.join(lines) + '\n'


# ── HTML builder ──────────────────────────────────────────────────────────────

def build_html(results):
    rows = [
        '<table>',
        '<thead>',
        '<tr>'
        '<th rowspan="2">Method</th>'
        '<th rowspan="2">Params (%)</th>'
        '<th colspan="4">CheXpert + MIMIC + VinDr</th>'
        '<th colspan="4">Fed-ISIC2019</th>'
        '<th colspan="4">Fed-GDR</th>'
        '</tr>',
        '<tr>'
        '<th>A<sub>G</sub></th><th>A<sub>P</sub></th><th>A<sub>U</sub></th><th>Ō (↑)</th>'
        '<th>A<sub>G</sub></th><th>A<sub>P</sub></th><th>A<sub>U</sub></th><th>Ō (↑)</th>'
        '<th>A<sub>G</sub></th><th>A<sub>P</sub></th><th>A<sub>U</sub></th><th>Ō (↑)</th>'
        '</tr>',
        '</thead>',
        '<tbody>',
    ]
    last_grp = None
    for alg, model, name, params, grp in METHOD_ORDER:
        if grp != last_grp:
            rows.append(f'<tr><td colspan="14"><strong>{GROUP_LABEL[grp]}</strong></td></tr>')
            last_grp = grp
        fd = results.get((alg, model), {})
        if fd:
            ag = [r['A_G']   for r in fd.values() if r.get('A_G')   is not None]
            ap = [r['A_P']   for r in fd.values() if r.get('A_P')   is not None]
            au = [r['A_U']   for r in fd.values() if r.get('A_U')   is not None]
            ob = [r['O_bar'] for r in fd.values() if r.get('O_bar') is not None]
            filled = [cell_agg(ag), cell_agg(ap), cell_agg(au), cell_agg(ob)]
        else:
            filled = ['', '', '', '']
        rows.append(
            '<tr>'
            f'<td>{name}</td><td>{params}</td>'
            '<td></td><td></td><td></td><td></td>'
            f'<td>{filled[0]}</td><td>{filled[1]}</td><td>{filled[2]}</td><td>{filled[3]}</td>'
            '<td></td><td></td><td></td><td></td>'
            '</tr>'
        )
    rows += ['</tbody>', '</table>']
    return '\n'.join(rows) + '\n'


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save_dir', default='./CLIP/ISIC/')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--md_out',   default='./results_isic.md')
    ap.add_argument('--html_out', default='./results_isic.html')
    ap.add_argument('--title',    default='')
    args = ap.parse_args()

    title = args.title or os.path.splitext(os.path.basename(args.md_out))[0].replace('_', ' ').title()

    results = collect(args.save_dir, args.seed)
    md   = build_markdown(results, title)
    html = build_html(results)

    with open(args.md_out, 'w') as f:
        f.write(md)
    with open(args.html_out, 'w') as f:
        f.write(html)

    n_done = sum(len(v) for v in results.values())
    print(f'Aggregated {n_done} fold results -> {args.md_out}, {args.html_out}')


if __name__ == '__main__':
    main()
