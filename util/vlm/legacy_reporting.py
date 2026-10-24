"""Reporting helpers for existing legacy VLM results; no experiment entry point."""
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess


def now():
    return datetime.now(timezone.utc).isoformat()


def write_text(path, content):
    temporary = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    temporary.write_text(content)
    temporary.replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        # A training process may still be writing its initial configuration.
        return {}


def first_file(directory, pattern):
    return next(iter(sorted(directory.glob(pattern))), None)


def csv_rows(path):
    if path is None:
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def format_bytes(value):
    if value is None:
        return '—'
    value = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024


def summarize_method(directory, job):
    rows = csv_rows(first_file(directory, '*_metrics.csv'))
    candidates = [row for row in rows if row.get('is_best') == '1' and row.get('O_bar')]
    best = max(candidates, key=lambda row: (float(row['X_val']), -int(row['round']))) if candidates else None
    progress_path = first_file(directory, '*_progress.json')
    progress = read_json(progress_path) if progress_path else {}
    config_path = first_file(directory, '*_config.json')
    config = read_json(config_path) if config_path else {}
    efficiency = progress.get('efficiency') or (rows[-1] if rows else config.get('initial_efficiency', {}))
    count = efficiency.get('trainable_params')
    percentage = efficiency.get('trainable_percentage')
    summary = {
        'algorithm': job['algorithm'], 'group': job['group'], 'role': job['role'],
        'method': job['method'], 'status': job['status'],
        'completed_training_rounds': progress.get('round', 0),
        'best_round': int(best['round']) if best else None,
        'G': float(best['A_G']) if best else None,
        'P': float(best['A_P']) if best else None,
        'U': float(best['A_U']) if best else None,
        'O': float(best['O_bar']) if best else None,
        'validation_X': float(best['X_val']) if best else None,
        'Params': f'{int(count)/1e6:.2f}M({float(percentage):.2f}%)' if count is not None else '—',
        'communication_to_best_bytes': int(best['communication_bytes']) if best else None,
        'communication_total_bytes': int(efficiency.get('communication_bytes', 0)),
        'training_peak_memory_bytes': int(efficiency.get('peak_memory_bytes', 0)),
        'metric': 'Normalized Exact-Match Accuracy (EM-ACC), fractions in this JSON',
        'selection': 'maximum validation X=(G_val+P_val)/2; earliest tie',
    }
    write_json(directory / 'summary.json', summary)
    return summary


def refresh(root, state):
    summaries = [summarize_method(root / job['algorithm'], job) for job in state['jobs']]
    columns = ['Group', 'Role', 'Method', 'Status', 'G (%)', 'P (%)', 'U (%)', 'O (%)',
               'Rounds', 'Params', 'Comm.', 'Memory', 'Trained rounds', 'Comm. actual']
    rows = []
    for item in summaries:
        rows.append([item['group'], item['role'], item['method'], item['status'],
                     *[f'{100*item[key]:.2f}' if item[key] is not None else '—' for key in ('G', 'P', 'U', 'O')],
                     item['best_round'] if item['best_round'] is not None else '—', item['Params'],
                     format_bytes(item['communication_to_best_bytes']),
                     format_bytes(item['training_peak_memory_bytes']) if item['completed_training_rounds'] else '—',
                     item['completed_training_rounds'], format_bytes(item['communication_total_bytes'])])
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(columns)
    writer.writerows(rows)
    write_text(root / 'results.csv', output.getvalue())
    lines = ['# VLM experiments', '', f'Updated (UTC): {now()}', '',
             '| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines += ['', 'G/P/U use normalized EM-ACC; O=(G+P+U)/3. G/P are macro means over the three visible datasets; U is the held-out dataset.',
              'P is measured after aggregation/broadcast with method-specific private parameters retained.',
              'Rounds and Comm. refer to the validation-selected best checkpoint. Comm. actual includes all completed training and evaluation communication.',
              'Communication estimates actual-dtype tensor upload/download bytes, including method-specific evaluation uploads; transport overhead is excluded.',
              'Memory is the maximum client training-stage PyTorch allocated peak across the run; gpu.csv separately samples device-wide memory, including evaluation.',
              'Running rows are provisional. A completed row requires the final result and checkpoint artifacts.', '']
    write_text(root / 'results.md', '\n'.join(lines))
    write_json(root / 'results.json', summaries)


def sample_gpu(directory, gpu):
    result = subprocess.run(['nvidia-smi', '-i', gpu,
                             '--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    if result.returncode:
        return
    path = directory / 'gpu.csv'
    exists = path.exists()
    with path.open('a', newline='') as stream:
        writer = csv.writer(stream)
        if not exists:
            writer.writerow(['utc', 'driver_timestamp', 'gpu_index', 'utilization_percent',
                             'used_MiB', 'total_MiB', 'power_W'])
        for row in csv.reader(result.stdout.splitlines()):
            writer.writerow([now(), *[value.strip() for value in row]])
