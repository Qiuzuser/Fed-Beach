#!/usr/bin/env python3
"""Run the nine requested VLM methods sequentially with per-method artifacts."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile

PROJECT = Path(__file__).resolve().parents[1]
METHODS = (
    ('fedavglora_vlm', 'LoRA', 'Global', 'FedAvg + LoRA'),
    ('fedsalora_vlm', 'LoRA', 'P', 'FedSA-LoRA-LLaVA†'),
    ('fedpego_vlm', 'LoRA', 'U', 'FedAvg + PEGO-LLaVA†'),
    ('promptfl_vlm', 'Prompt', 'Global', 'PromptFL-LLaVA'),
    ('fedpgp_vlm', 'Prompt', 'P', 'FedPGP-LLaVA†'),
    ('trip_vlm', 'Prompt', 'U', 'TRIP-LLaVA†'),
    ('feddat_vlm', 'Adapter', 'Global', 'FedDAT-LLaVA†'),
    ('c2a_vlm', 'Adapter', 'P', 'C2A-LLaVA'),
    ('fedsdaf_vlm', 'Adapter', 'U', 'FedSDAF-LLaVA†'),
)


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
    lines += ['', 'G/P/U use normalized EM-ACC; O=(G+P+U)/3. G/P are macro means over six SLAKE clients.',
              'P is measured after aggregation/broadcast with method-specific private parameters retained.',
              'Rounds and Comm. refer to the validation-selected best checkpoint. Comm. actual includes all completed training and evaluation communication.',
              'Communication estimates actual-dtype tensor upload/download bytes, including method-specific evaluation uploads; transport overhead is excluded.',
              'Memory is the maximum client training-stage PyTorch allocated peak across the run; gpu.csv separately samples device-wide memory, including evaluation.',
              'Running rows are provisional. A completed row requires the final result and checkpoint artifacts.', '']
    write_text(root / 'results.md', '\n'.join(lines))
    write_json(root / 'results.json', summaries)


def prepare(root, gpu):
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / 'queue_status.json'
    if status_path.exists():
        return read_json(status_path)
    environment = {key: os.environ[key] for key in
                   ('VLM_PYTHON', 'VLM_MODEL', 'VLM_CLIP_MODEL', 'VLM_DATA_ROOT', 'BNB_CUDA_VERSION')}
    environment.update(VLM_CHECKPOINT_EVERY='10', VLM_SEED='0', PYTHONUNBUFFERED='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8')
    state = {'created_utc': now(), 'gpu': gpu, 'environment': environment, 'jobs': []}
    for algorithm, group, role, name in METHODS:
        directory = root / algorithm
        directory.mkdir(exist_ok=True)
        command = ['bash', str(PROJECT / 'run_vlm_benchmark.sh'), gpu, algorithm]
        job = {'algorithm': algorithm, 'method': name, 'group': group, 'role': role,
               'status': 'pending', 'command': command}
        state['jobs'].append(job)
        write_json(directory / 'launch.json', {
            **job, 'environment': {**environment, 'VLM_SAVE_DIR': str(directory)},
            'protocol': {'rounds_max': 200, 'local_epochs': 1, 'batch': 16, 'eval_every': 5,
                         'checkpoint_every': 10, 'patience_evaluations': 8, 'min_rounds': 50,
                         'min_delta': 0.001, 'seed': 0},
        })
    provenance = root / 'provenance'
    provenance.mkdir(exist_ok=True)
    provenance.joinpath('pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    provenance.joinpath('working-tree.patch').write_bytes(subprocess.check_output(['git', 'diff'], cwd=PROJECT))
    state['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip()
    files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard'],
                                    cwd=PROJECT, text=True).splitlines()
    hashes = {}
    with tarfile.open(provenance / 'source.tar.gz', 'w:gz') as archive:
        for relative in sorted(set(files)):
            path = PROJECT / relative
            if path.suffix not in ('.py', '.sh', '.txt', '.md', '.toml') or relative.startswith(('archive/', 'VLM/', 'CLIP/')):
                continue
            archive.add(path, arcname=relative)
            hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(provenance / 'source-sha256.json', hashes)
    write_json(status_path, state)
    refresh(root, state)
    return state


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


def run(root, state, poll_seconds):
    for job in state['jobs']:
        if job['status'] == 'completed':
            continue
        directory = root / job['algorithm']
        child_pid = job.get('child_pid') if job['status'] == 'running' else None
        if child_pid and Path(f'/proc/{child_pid}').exists():
            raise RuntimeError(f'Existing trainer process {child_pid}; refusing to launch a duplicate')
        environment = {**os.environ, **state['environment'], 'VLM_SAVE_DIR': str(directory)}
        with (directory / 'train.log').open('a', buffering=1) as log:
            log.write(f'\nSuite launch (UTC): {now()}\n')
            process = subprocess.Popen(job['command'], cwd=PROJECT, env=environment,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            job.update(status='running', child_pid=process.pid, started_utc=now())
            state['supervisor_pid'] = os.getpid()
            write_json(root / 'queue_status.json', state)
            print(f'{now()} START {job["algorithm"]} pid={process.pid}', flush=True)
            try:
                while True:
                    refresh(root, state)
                    sample_gpu(directory, state['gpu'])
                    try:
                        result = process.wait(timeout=poll_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                job.update(status='interrupted', ended_utc=now())
                write_json(root / 'queue_status.json', state)
                raise
        required = ('*_result.txt', '*_config.json', '*_last.pth', '*_metrics.csv', '*_loss.csv', '*_loss.png')
        missing = [pattern for pattern in required if not first_file(directory, pattern)]
        best_exists = any(not path.name.endswith('_last.pth') for path in directory.glob('*.pth'))
        job.update(status='completed' if result == 0 and not missing and best_exists else 'failed',
                   exit_code=result, ended_utc=now(), missing_artifacts=missing)
        write_json(root / 'queue_status.json', state)
        refresh(root, state)
        print(f'{now()} {job["status"].upper()} {job["algorithm"]} exit={result}', flush=True)
    state['ended_utc'] = now()
    write_json(root / 'queue_status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT / 'VLM_new')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--poll-seconds', type=int, default=30)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        refresh(root, read_json(root / 'queue_status.json'))
        return
    with (root / '.suite.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = prepare(root, args.gpu)
        if not args.prepare_only:
            run(root, state, max(1, args.poll_seconds))


if __name__ == '__main__':
    main()
