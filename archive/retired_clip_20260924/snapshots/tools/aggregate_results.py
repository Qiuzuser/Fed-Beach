#!/usr/bin/env python3
"""Aggregate LOO single-fold results into Markdown + HTML tables.

Reads per-fold result files ({save_dir}/{alg}_{model}_unseen{N}_seed{S}_result.txt)
written by main_leave_one_out.py, or falls back to reading the last is_best=1 row
from the corresponding _metrics.csv if the .txt is absent.

Safe to call repeatedly while training is in progress; overwrites the outputs.

Usage:
    # ISIC
    python tools/aggregate_results.py --save_dir ./CLIP_v3/ISIC/ --folds 6
    # GDR
    python tools/aggregate_results.py --save_dir ./CLIP_v3/GDR/ --folds 6 --watch
"""
import argparse
import csv
from html import escape
import os
import re
import time
from statistics import mean, pstdev

# ── Method registry ───────────────────────────────────────────────────────────
# (alg, model, display_name, group, primary_role)
METHOD_ORDER = [
    ('zeroshot',    'biomedclip_zeroshot',    'Zero-shot CLIP',     'Baselines', 'Global baseline'),
    ('fedavg',      'biomedclip',             'FedAvg + Full-FT',   'Baselines', 'Global'),
    ('promptfl',    'biomedclip_prompt',      'PromptFL',           'Prompt',    'Global'),
    ('fedpgp',      'biomedclip_fedpgp',      'FedPGP',             'Prompt',    'Personalized'),
    ('fedtpg',      'biomedclip_fedtpg',      'FedTPG',             'Prompt',    'Prompt-conditioned'),
    ('fedclip',     'biomedclip_fedclip',     'FedCLIP',            'Adapter',   'Efficient global'),
    ('fedmedclip',  'biomedclip_fedmedclip',  'FedMedCLIP',         'Adapter',   'Adaptation'),
    ('faaclip',     'biomedclip_faaclip',     'FAA-CLIP',           'Adapter',   'Generalization-oriented'),
    ('fedavglora',  'biomedclip_lora',        'FedLoRA',            'LoRA',      'Global'),
    ('fedsalora',   'biomedclip_lora',        'FedSA-LoRA',         'LoRA',      'Personalized'),
    ('ffalora',     'biomedclip_ffalora',     'FFA-LoRA',           'LoRA',      'Efficiency-oriented'),
    ('lastkblocks', 'biomedclip_lastkblocks', 'Selective Layer FT', 'Selective', 'Global'),
    ('fedselect',   'biomedclip_fedselect',   'FedSelect',          'Selective', 'Personalized'),
    ('surgicalft',  'biomedclip_surgicalft',  'Surgical FT',        'Selective', 'Generalization-oriented'),
]

EXTRA_METHOD_ORDER = [
    ('clipast', 'biomedclip_ast', 'FedAvg + CLIP-AST†', 'Selective', 'Generalization evaluation (federated adaptation)'),
    ('tripclip', 'biomedclip_trip', 'TRIP-CLIP', 'Prompt', 'Generalization-oriented'),
    ('fedpego', 'biomedclip_pego', 'FedAvg + PEGO-CLIP', 'LoRA', 'Generalization-oriented'),
    ('fedavglora_r16', 'biomedclip_lora', 'FedAvg + LoRA (r=16)', 'LoRA', 'Matched parameter budget'),
    ('fedotp', 'biomedclip_otp', 'FedOTP', 'Prompt', 'Additional method'),
    ('fedapt', 'biomedclip_apt', 'FedAPT', 'Prompt', 'Additional method'),
    ('clipadapter', 'biomedclip_adapter', 'CLIP-Adapter', 'Adapter', 'Additional method'),
    ('facmic', 'biomedclip_facmic', 'FACMIC', 'Adapter', 'Additional method'),
    ('fedmedclip_fam_only', 'biomedclip_fedmedclip', 'FedMedCLIP FAM-only', 'Adapter', 'Ablation'),
    ('lppp', 'biomedclip_lppp', 'LP++', 'Selective', 'Additional method'),
    ('bitfit', 'biomedclip_bitfit', 'BitFit', 'Selective', 'Additional method'),
]

GROUP_LABEL = {
    'Baselines': '— Baselines —',
    'Prompt':    '— Prompt —',
    'Adapter':   '— Adapter —',
    'LoRA':      '— LoRA —',
    'Selective': '— Selective —',
}

FLOAT_RE = re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')
BYTE_UNITS = {
    'B': 1,
    'KB': 1000,
    'MB': 1000 ** 2,
    'GB': 1000 ** 3,
    'TB': 1000 ** 4,
    'KIB': 1024,
    'MIB': 1024 ** 2,
    'GIB': 1024 ** 3,
    'TIB': 1024 ** 4,
}
EFFICIENCY_FIELDS = (
    'deployed_trainable_params', 'deployed_total_params',
    'deployed_trainable_percentage', 'trainable_params', 'total_params',
    'trainable_percentage', 'cumulative_upload_bytes',
    'cumulative_download_bytes', 'cumulative_communication_bytes',
    'upload_bytes', 'download_bytes', 'communication_bytes',
    'peak_memory_bytes',
    'reference_total_params', 'evaluation_upload_bytes', 'evaluation_download_bytes',
)
CLIENT_EFFICIENCY_RE = re.compile(
    r'^(?:trainable_params|total_params|trainable_percentage|peak_memory)_C\d+'
    r'(?:_bytes)?$')


# ── Parsers ───────────────────────────────────────────────────────────────────


def parse_result_file(filepath):
    """Read legacy/current final mean ± std rows (migrated ISIC collector API)."""
    try:
        with open(filepath, encoding='utf-8') as handle:
            content = handle.read()
    except FileNotFoundError:
        return None
    number = FLOAT_RE.pattern
    rows = re.compile(
        rf'^\s*(A_G|A_P|A_U|O(?:_bar)?)\s*'
        rf'(?:\([^\n)]*\))?\s*:?\s+({number})\s*±\s*({number})\s*$',
        re.MULTILINE)
    metrics = {}
    for match in rows.finditer(content):
        name = 'O' if match[1] in {'O', 'O_bar'} else match[1]
        metrics[name] = (float(match[2]), float(match[3]))
    return metrics or None


def _number(text):
    match = FLOAT_RE.search(text or '')
    return float(match.group(0)) if match else None


def _bytes(text):
    match = re.search(
        r'([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([KMGT]i?B|B)\b',
        text or '', re.IGNORECASE)
    if not match:
        return None
    return int(round(float(match.group(1)) * BYTE_UNITS[match.group(2).upper()]))


def _parse_result_txt(path):
    """Read both legacy and protocol-v2 ``*_result.txt`` files."""
    out = {
        'best_round': None,
        'G_val': None, 'P_val': None, 'X_val': None,
        'A_G': None, 'A_P': None, 'A_U': None, 'O_bar': None,
    }
    try:
        with open(path) as f:
            for raw_line in f:
                line = raw_line.strip()
                value = _number(line.partition(':')[2])
                if line.startswith(('Best round:', 'Best Epoch:')):
                    out['best_round'] = int(value) if value is not None else None
                elif line.startswith('Actual training rounds:'):
                    out['stopped_round'] = int(value) if value is not None else None
                elif line.startswith('Full BiomedCLIP reference parameters:'):
                    out['reference_total_params'] = int(value) if value is not None else None
                elif line.startswith('G_val:'):
                    out['G_val'] = value
                elif line.startswith('P_val:'):
                    out['P_val'] = value
                elif line.startswith('X_val:'):
                    out['X_val'] = value
                elif line.startswith('A_G'):
                    out['A_G'] = value
                elif line.startswith('A_P'):
                    out['A_P'] = value
                elif line.startswith('A_U'):
                    out['A_U'] = value
                elif line.startswith('O_bar') or line.startswith('O '):
                    out['O_bar'] = value
                elif line.startswith('Deployed trainable parameters:'):
                    out['deployed_trainable_params'] = int(value or 0)
                    percent = re.search(r'\(([-+\d.eE]+)%\)', line)
                    if percent:
                        out['deployed_trainable_percentage'] = float(
                            percent.group(1))
                elif line.startswith('Deployed total parameters:'):
                    out['deployed_total_params'] = int(value or 0)
                elif line.startswith('Client ') and 'deployed parameters:' in line:
                    client = re.match(
                        r'Client (\d+) deployed parameters:\s*(\d+)/(\d+)\s*'
                        r'\(([-+\d.eE]+)% trainable\), peak memory\s*(.*)',
                        line)
                    if client:
                        client_id = client.group(1)
                        out[f'trainable_params_C{client_id}'] = int(client.group(2))
                        out[f'total_params_C{client_id}'] = int(client.group(3))
                        out[f'trainable_percentage_C{client_id}'] = float(
                            client.group(4))
                        out[f'peak_memory_C{client_id}_bytes'] = _bytes(
                            client.group(5))
                elif line.startswith(('Cumulative upload through best:', 'Cumulative upload through stop:')):
                    out['cumulative_upload_bytes'] = _bytes(line)
                elif line.startswith(('Cumulative download through best:', 'Cumulative download through stop:')):
                    out['cumulative_download_bytes'] = _bytes(line)
                elif line.startswith(('Cumulative communication through best:', 'Cumulative communication through stop:')):
                    out['cumulative_communication_bytes'] = _bytes(line)
                elif line.startswith('Overall peak memory:'):
                    out['peak_memory_bytes'] = _bytes(line)
    except FileNotFoundError:
        return None
    return out if out['A_G'] is not None else None


def _csv_number(row, *names):
    for name in names:
        value = row.get(name)
        if value not in (None, ''):
            try:
                return float(value)
            except ValueError:
                continue
    return None


def _parse_metrics_csv(path):
    """Fallback: read the last best row from legacy or protocol-v2 CSV."""
    best = None
    last = None
    try:
        with open(path) as f:
            for row in csv.DictReader(f):
                last = row
                if row.get('is_best', '0').strip() != '1':
                    continue
                best = {
                    'best_round': _csv_number(
                        row, 'best_round', 'round', 'best_epoch'),
                    'G_val': _csv_number(row, 'G_val', 'best_G_val'),
                    'P_val': _csv_number(row, 'P_val', 'best_P_val'),
                    'X_val': _csv_number(
                        row, 'X_val', 'best_X_val', 'val_acc_mean'),
                    'A_G': _csv_number(row, 'A_G'),
                    'A_P': _csv_number(row, 'A_P'),
                    'A_U': _csv_number(row, 'A_U'),
                    'O_bar': _csv_number(row, 'O_bar', 'O'),
                }
                if best['best_round'] is not None:
                    best['best_round'] = int(best['best_round'])
                efficiency_fields = [
                    field for field in row
                    if field in EFFICIENCY_FIELDS
                    or CLIENT_EFFICIENCY_RE.match(field)
                ]
                for field in efficiency_fields:
                    value = _csv_number(row, field)
                    if value is not None:
                        best[field] = value
                if best['A_G'] is None:
                    best = None
    except FileNotFoundError:
        return None
    if best is not None and last is not None:
        best['stopped_round'] = int(_csv_number(last, 'round') or 0)
        for field in last:
            if field in EFFICIENCY_FIELDS or CLIENT_EFFICIENCY_RE.match(field):
                value = _csv_number(last, field)
                if value is not None:
                    best[field] = value
    return best


def _discover_fold_ids(save_dir, seed):
    try:
        filenames = os.listdir(save_dir)
    except FileNotFoundError:
        return []
    pattern = re.compile(
        rf'_unseen(\d+)_seed{re.escape(str(seed))}_(?:result\.txt|metrics\.csv)$')
    return sorted({
        int(match.group(1))
        for filename in filenames
        if (match := pattern.search(filename)) is not None
    })


def collect(save_dir, seed, method_order=METHOD_ORDER):
    results = {}
    fold_ids = _discover_fold_ids(save_dir, seed)
    for alg, model, _, _, _ in method_order:
        per_fold = {}
        for unseen_id in fold_ids:
            stem = f'{alg}_{model}_unseen{unseen_id}_seed{seed}'
            result = _parse_result_txt(
                os.path.join(save_dir, stem + '_result.txt'))
            if result is None:
                result = _parse_metrics_csv(
                    os.path.join(save_dir, stem + '_metrics.csv'))
            if result is not None:
                per_fold[unseen_id] = result
        results[(alg, model)] = per_fold
    return results


# ── Formatting ────────────────────────────────────────────────────────────────

def fmt(v, digits=4):
    return f'{v:.{digits}f}' if v is not None else '-'


def cell_agg(xs, digits=4):
    if not xs:
        return '-'
    if len(xs) == 1:
        return f'{xs[0]:.{digits}f}'
    return f'{mean(xs):.{digits}f}±{pstdev(xs):.{digits}f}'


def _compact_count(value):
    value = float(value)
    for suffix in ('', 'K', 'M', 'B', 'T'):
        if abs(value) < 1000.0 or suffix == 'T':
            return f'{value:.1f}{suffix}' if suffix else str(int(value))
        value /= 1000.0


def _format_bytes(value):
    value = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(value) < 1024.0 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024.0


def _aggregate_field(folds, field):
    return [float(result[field]) for result in folds.values()
            if result.get(field) is not None]


def _params_cell(folds):
    counts = _aggregate_field(folds, 'deployed_trainable_params')
    percentages = _aggregate_field(folds, 'deployed_trainable_percentage')
    if not counts:
        return '-'
    count_text = f'{mean(counts) / 1e6:.2f}M'
    if len(counts) > 1 and pstdev(counts) > 0:
        count_text += f'±{pstdev(counts) / 1e6:.2f}M'
    if percentages:
        count_text += f' ({cell_agg(percentages, 2)}%)'
    return count_text


def _bytes_cell(folds, field):
    values = _aggregate_field(folds, field)
    if not values:
        return '-'
    if len(values) == 1:
        return _format_bytes(values[0])
    return f'{_format_bytes(mean(values))}±{_format_bytes(pstdev(values))}'


# ── Markdown builder ──────────────────────────────────────────────────────────

def build_markdown(results, title, method_order=METHOD_ORDER, expected_folds=None):
    lines = [f'# {title}', '']
    fold_ids = sorted({
        unseen_id for folds in results.values() for unseen_id in folds
    })
    total_folds = expected_folds or len(fold_ids)

    lines += ['## Single-fold results', '',
              '| Method | Role | Unseen | A_G | A_P | A_U | O |',
              '|---|---|---:|---:|---:|---:|---:|']
    last_grp = None
    for alg, model, name, grp, role in method_order:
        if grp != last_grp:
            lines.append(f'| **{GROUP_LABEL[grp]}** | | | | | | |')
            last_grp = grp
        folds = results.get((alg, model), {})
        for unseen_id in fold_ids:
            result = folds.get(unseen_id)
            if result is None:
                lines.append(
                    f'| {name} | {role} | {unseen_id} | - | - | - | - |')
            else:
                lines.append(
                    f'| {name} | {role} | {unseen_id} | '
                    f'{fmt(result["A_G"])} | {fmt(result["A_P"])} | '
                    f'{fmt(result["A_U"])} | {fmt(result["O_bar"])} |')

    lines += [
        '', '## Per-method aggregated results (mean ± std over completed folds)', '',
        '| Method | Role | Trainable Params (M / % of full BiomedCLIP) | #Folds | Best Round | Actual Rounds | Comm. through stop | Training Memory (client max) | A_G | A_P | A_U | O |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    last_grp = None
    for alg, model, name, grp, role in method_order:
        if grp != last_grp:
            lines.append(
                f'| **{GROUP_LABEL[grp]}** | | | | | | | | | | | |')
            last_grp = grp
        folds = results.get((alg, model), {})
        completed = len(folds)
        denominator = total_folds or completed
        if completed == 0:
            lines.append(
                f'| {name} | {role} | - | 0/{denominator} | - | - | - | - | - | - | - | - |')
            continue

        lines.append(
            f'| {name} | {role} | {_params_cell(folds)} | '
            f'{completed}/{denominator} | '
            f'{cell_agg(_aggregate_field(folds, "best_round"), 2)} | '
            f'{cell_agg(_aggregate_field(folds, "stopped_round"), 2)} | '
            f'{_bytes_cell(folds, "cumulative_communication_bytes")} | '
            f'{_bytes_cell(folds, "peak_memory_bytes")} | '
            f'{cell_agg(_aggregate_field(folds, "A_G"))} | '
            f'{cell_agg(_aggregate_field(folds, "A_P"))} | '
            f'{cell_agg(_aggregate_field(folds, "A_U"))} | '
            f'{cell_agg(_aggregate_field(folds, "O_bar"))} |')

    return '\n'.join(lines) + '\n'


# ── HTML builder ──────────────────────────────────────────────────────────────

def build_html(results, method_order=METHOD_ORDER, title='CLIP benchmark'):
    rows = [
        '<table>',
        f'<caption>{escape(title)}</caption>',
        '<thead>',
        '<tr>'
        '<th>Method</th>'
        '<th>Role</th>'
        '<th>Trainable Params (M / % of full BiomedCLIP)</th>'
        '<th>A<sub>G</sub></th><th>A<sub>P</sub></th><th>A<sub>U</sub></th><th>Ō (↑)</th>'
        '</tr>',
        '</thead>',
        '<tbody>',
    ]
    last_grp = None
    for alg, model, name, grp, role in method_order:
        if grp != last_grp:
            rows.append(
                f'<tr><td colspan="7"><strong>{GROUP_LABEL[grp]}</strong></td></tr>')
            last_grp = grp
        folds = results.get((alg, model), {})
        if folds:
            filled = [
                cell_agg(_aggregate_field(folds, metric))
                for metric in ('A_G', 'A_P', 'A_U', 'O_bar')
            ]
        else:
            filled = ['', '', '', '']
        rows.append(
            '<tr>'
            f'<td>{name}</td><td>{role}</td><td>{_params_cell(folds)}</td>'
            f'<td>{filled[0]}</td><td>{filled[1]}</td><td>{filled[2]}</td><td>{filled[3]}</td>'
            '</tr>'
        )
    rows += ['</tbody>', '</table>']
    return '\n'.join(rows) + '\n'


# ── Entry point ───────────────────────────────────────────────────────────────

def progress_table(save_dir, seed, method_order=METHOD_ORDER, expected_folds=None):
    """Inspect text/CSV artifacts without loading models or checkpoint tensors."""
    fold_ids = (list(range(expected_folds)) if expected_folds is not None
                else _discover_fold_ids(save_dir, seed))
    results = collect(save_dir, seed, method_order)
    lines = [
        f'Progress: {save_dir} | seed={seed}',
        'Complete = final result file; recorded = CSV only (not proof of a live process).',
        '| Method | Complete | Recorded only | Pending | Last recorded round | G | P | U | O |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for alg, model, name, _, _ in method_order:
        completed = recorded = 0
        last_round = None
        for fold in fold_ids:
            stem = os.path.join(save_dir, f'{alg}_{model}_unseen{fold}_seed{seed}')
            result = _parse_result_txt(stem + '_result.txt')
            csv_path = stem + '_metrics.csv'
            if result is not None and all(
                    result.get(key) is not None for key in ('A_G', 'A_P', 'A_U', 'O_bar')):
                completed += 1
                round_num = result.get('stopped_round', result.get('best_round'))
                if round_num is not None:
                    last_round = max(last_round or 0, round_num)
            elif os.path.isfile(csv_path):
                recorded += 1
            try:
                with open(csv_path, newline='') as handle:
                    for row in csv.DictReader(handle):
                        round_num = _csv_number(row, 'round')
                        if round_num is not None:
                            last_round = max(last_round or 0, int(round_num))
            except FileNotFoundError:
                pass
        folds = results[(alg, model)]
        metrics = ' | '.join(cell_agg(_aggregate_field(folds, key))
                             for key in ('A_G', 'A_P', 'A_U', 'O_bar'))
        lines.append(
            f'| {name} | {completed}/{len(fold_ids)} | {recorded} | '
            f'{len(fold_ids) - completed - recorded} | '
            f'{last_round if last_round is not None else "-"} | {metrics} |')
    if expected_folds is None:
        lines.append('Fold count is inferred from artifacts; pass --folds for the full planned budget.')
    lines.append('CSV-only scores are provisional; completed runs use their final result files.')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save_dir', default='./CLIP_v3/ISIC/')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--md_out', help='Markdown path (default: SAVE_DIR/results.md)')
    ap.add_argument('--html_out', help='HTML path (default: SAVE_DIR/results.html)')
    ap.add_argument('--title',    default='')
    ap.add_argument('--include_extra', action='store_true',
                    help='Include the seven additional CLIP methods in the tables')
    ap.add_argument('--folds', type=int, help='Planned folds: ISIC/GDR=6, Camelyon17/COVIDXR=5')
    display = ap.add_mutually_exclusive_group()
    display.add_argument('--print', dest='print_only', action='store_true',
                         help='Print progress and result tables once without writing reports')
    display.add_argument('--watch', action='store_true',
                         help='Periodically print progress without writing reports')
    ap.add_argument('--interval', type=float, default=10,
                    help='Seconds between --watch updates (default: 10)')
    args = ap.parse_args()
    if args.folds is not None and args.folds <= 0:
        ap.error('--folds must be positive')
    if args.interval <= 0:
        ap.error('--interval must be positive')
    if (args.watch or args.print_only) and (args.md_out or args.html_out):
        ap.error('--print/--watch do not write files; omit --md_out/--html_out')

    title = args.title or os.path.basename(os.path.normpath(args.save_dir)) + ' benchmark'
    expected_folds = args.folds
    if expected_folds is None:
        expected_folds = {'ISIC': 6, 'GDR': 6, 'Camelyon17': 5, 'COVIDXR': 5}.get(
            os.path.basename(os.path.normpath(args.save_dir)))

    method_order = METHOD_ORDER + EXTRA_METHOD_ORDER if args.include_extra else METHOD_ORDER
    if args.watch:
        try:
            while True:
                print(progress_table(args.save_dir, args.seed, method_order, expected_folds),
                      flush=True)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return
    results = collect(args.save_dir, args.seed, method_order)
    md   = build_markdown(results, title, method_order, expected_folds)
    html = build_html(results, method_order, title)
    if args.print_only:
        print(progress_table(args.save_dir, args.seed, method_order, expected_folds))
        print(md)
        return

    md_out = args.md_out or os.path.join(args.save_dir, 'results.md')
    html_out = args.html_out or os.path.join(args.save_dir, 'results.html')
    for path in (md_out, html_out):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write(md)
    with open(html_out, 'w', encoding='utf-8') as f:
        f.write(html)

    n_done = sum(len(v) for v in results.values())
    print(f'Aggregated {n_done} fold results -> {md_out}, {html_out}')


if __name__ == '__main__':
    main()
