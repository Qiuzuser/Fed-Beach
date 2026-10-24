#!/usr/bin/env python3
"""Run the historical ISIC recipe with persistent queues and a live dataset report.

The shell launcher remains the source of training commands. This supervisor
does not load models or checkpoints; completed folds are reused only when the
saved run configuration matches the requested configuration.
"""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {'isic': ('tools/clip/run_isic_legacy_benchmark.sh', 6, 'ISIC')}

if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from main_leave_one_out import parse_args as training_args
from util.clip.evaluation import _experiment_metadata
from util.clip.methods import CLIP_METHODS
from tools.clip.aggregate_results import collect, build_markdown, build_html, progress_table


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def resolved_arguments(task):
    command = task['command']
    return training_args(command[command.index('main_leave_one_out.py') + 1:])


def stem(task):
    args = resolved_arguments(task)
    return Path(args.save_path) / f'{args.alg}_{args.model}_unseen{args.unseen_client_id}_seed{args.seed}'


def matching_completed(task):
    """Do not reuse results from another protocol, label mapping or recipe."""
    base = stem(task)
    result_path = Path(str(base) + '_result.json')
    if not result_path.exists():
        return False
    result = json.loads(result_path.read_text())
    required = ('A_G', 'A_P', 'A_U', 'O_bar', 'best_round', 'stopped_round')
    if any(result.get(k) is None for k in required):
        return False
    for suffix in ('.pth', '_last.pth', '_result.txt', '_config.json'):
        if not Path(str(base) + suffix).is_file():
            raise ValueError(f'Incomplete completed-run artifacts: {base}{suffix}')
    config = json.loads(Path(str(base) + '_config.json').read_text())
    args = argparse.Namespace(**copy.deepcopy(config['arguments']))
    vars(args).update(vars(resolved_arguments(task)))
    if args.dataset == 'fed_isic2019':
        # Derive identity from the requested data, never inherit the old saved
        # split when deciding whether a completed experiment can be reused.
        from datautil.clip.isic_split import load_split
        _, manifest, _ = load_split(Path(args.root_dir) / 'fed-isic2019',
                                    getattr(args, 'isic_split_dir', None))
        args.dataset_split_protocol = manifest['protocol']
        args.dataset_split_fingerprint = manifest['assignments_sha256']
    if _experiment_metadata(args) != config['experiment_metadata']:
        raise ValueError(f'Completed result has a different configuration; use another output directory: {base}')
    return True


def migrate_flat_fedavg(directory):
    """Rename existing artifacts on the same filesystem, without copying weights."""
    files = sorted(p for p in directory.iterdir() if p.name.startswith('fedavg_biomedclip_'))
    if not files:
        return
    for name in ('README.md', 'launch.json', 'launcher.log', 'results.md', 'results.html',
                 'logs', 'attempt_01_checkpoint_oom', 'before_checkpoint_interval_5',
                 'before_checkpoint_interval_10'):
        path = directory / name
        if path.exists():
            files.append(path)
    target = directory / 'fedavg'
    target.mkdir(exist_ok=True)
    for source in files:
        if (target / source.name).exists():
            raise FileExistsError(target / source.name)
    manifest = {'moved_at_utc': now(), 'operation': 'rename; original file contents unchanged',
                'files': [{'from': str(p), 'to': str(target / p.name)} for p in files]}
    write_json(target / 'relocation.json', manifest)
    for source in files:
        source.rename(target / source.name)


def optimizer_recipe(args):
    """Planned recipe from current algorithms; recorded optimizer groups override it for audits."""
    alg = args.alg
    recipe = {'source': f'alg/{alg}.py', 'lr': args.lr, 'weight_decay': args.weight_decay,
              'lifecycle': 'per-client persistent', 'scheduler': 'none'}
    if alg in ('fedavg', 'fedavglora', 'tripclip', 'fedmedclip', 'clipast', 'fedpego', 'fedclip', 'fedclipga', 'fedspu'):
        recipe.update(optimizer='AdamW', betas=[.9, .999], eps=1e-8)
        if alg == 'fedavg':
            recipe['weight_decay'] = .05
        elif alg == 'fedavglora':
            recipe.update(scheduler='cosine per optimizer step', eta_min=args.lora_eta_min)
        elif alg == 'fedpego':
            recipe.update(optimizer='Adam')
        elif alg == 'fedspu':
            recipe.update(eps=1e-4, lifecycle='reset each communication round', scheduler='continuous client-step cosine', neuron_fraction=args.spu_neuron_fraction)
        elif alg == 'clipast':
            recipe.update(eps=1e-4, scheduler='cosine per optimizer step; separate search stage')
        elif alg in ('fedclip', 'fedclipga', 'fedmedclip', 'tripclip'):
            recipe.update(betas=[.9, .98], eps=1e-6, lifecycle='reset each communication round')
            if alg in ('fedclip','fedclipga'):
                recipe['optimizer'] = 'Adam'
            elif alg == 'tripclip':
                recipe.update(eps=1e-7, scheduler='round exponential', gamma=args.trip_gamma)
            else:
                recipe.update(mlp_lr=args.lr_mlp, scheduler='round exponential', gamma=args.fedmedclip_gamma)
    else:
        recipe.update(optimizer='SGD', momentum=0.)
        if alg in ('promptfl', 'fedpgp'):
            recipe['momentum'] = .9
            if alg == 'fedpgp':
                recipe['weight_decay'] = 5e-4
            else:
                recipe.update(scheduler='one local epoch constant warmup then cosine',
                              warmup_lr=args.prompt_warmup_lr if alg == 'promptfl' else 1e-5)
        elif alg == 'lastkblocks':
            recipe.update(scheduler='round multiplier', gamma=args.sel_lr_decay,
                          decay_step=args.sel_lr_decay_step)
    return recipe


def process_identity(pid):
    """Read only the argv/start time of a specifically recorded training PID."""
    try:
        proc = Path('/proc') / str(pid)
        command = proc.joinpath('cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        fields = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        return [v.decode() for v in command], fields[19], fields[0]
    except (OSError, IndexError):
        return None


class AdoptedProcess:
    """Keep existing training alive across an intentional supervisor restart."""
    def __init__(self, task):
        self.task = task
        self.pid = task['pid']
        identity = process_identity(self.pid)
        if identity is None or identity[0] != task['command'] or identity[2] == 'Z':
            raise ValueError(f'Cannot verify recorded training process {self.pid}')
        self.start_ticks = identity[1]

    def poll(self):
        identity = process_identity(self.pid)
        if identity is not None and identity[1] == self.start_ticks and identity[2] != 'Z':
            return None
        # This process is not our child. Record completion from validated output,
        # and explicitly avoid claiming to know its OS exit code.
        self.task['exit_code_observed'] = False
        try:
            return 0 if matching_completed(self.task) else 1
        except (ValueError, OSError):
            return 1

    def terminate(self):
        if self.poll() is None:
            os.kill(self.pid, signal.SIGTERM)


def create_plan(args):
    launcher, folds, _ = DATASETS[getattr(args, 'dataset', 'isic')]
    env = dict(os.environ, CLIP_PYTHON=sys.executable, CLIP_PLAN_ONLY='1',
               CLIP_SAVE_DIR=str(args.save_dir), CLIP_DATA_ROOT=str(args.data_root), CLIP_SEED=str(args.seed))
    output = subprocess.run(['bash', str(ROOT / launcher), args.gpus, 'all', 'all'],
                            cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    tasks = [json.loads(line) for line in output.stdout.splitlines()]
    if len(tasks) != folds * len(CLIP_METHODS):
        raise ValueError('Incomplete launcher plan')
    order = {row[0]: i for i, row in enumerate(CLIP_METHODS)}
    # Run one fold from each method before the next fold, exposing setup errors early.
    tasks.sort(key=lambda t: (t['fold'], order[t['method']]))
    for task in tasks:
        task['id'] = f"{task['method']}_unseen{task['fold']}_seed{args.seed}"
        task['status'] = 'completed_existing' if matching_completed(task) else 'pending'
        task['gpu'] = task['pid'] = None
        Path(task['log']).parent.mkdir(parents=True, exist_ok=True)
    return tasks


def report(directory, tasks, seed, suite_state):
    _, folds, label = DATASETS[suite_state.get('dataset', 'isic')]
    results = collect(str(directory), seed)
    title = f'{label} — 13 methods, {folds} held-out clients (BACC)'
    atomic_text(directory / 'results.md', build_markdown(results, title, expected_folds=folds))
    atomic_text(directory / 'results.html', build_html(results, title=title))
    atomic_text(directory / 'progress.md', progress_table(str(directory), seed, expected_folds=folds))
    write_json(directory / 'suite_status.json', dict(suite_state, updated_at_utc=now(), tasks=tasks))
    configs = {}
    rows = [f'# {label} 超参数与优化器', '',
            '计划值取自启动脚本及当前算法；每折的 actual_configs 保存实际运行记录。',
            '待运行方法不填造实测值；完整参数、日程和各折优化器参数组见 hyperparameters.json。', '',
            '| 方法 | 优化器 | 初始学习率 | Weight decay | 日程 | 完成折数 |',
            '|---|---|---:|---:|---|---:|']
    for alg, _, label, family, role in CLIP_METHODS:
        jobs = [t for t in tasks if t['method'] == alg]
        arguments = resolved_arguments(jobs[0])
        recipe = optimizer_recipe(arguments)
        actual = {}
        for job in jobs:
            path = Path(str(stem(job)) + '_config.json')
            if path.exists():
                data = json.loads(path.read_text())
                actual[str(job['fold'])] = {key: data.get(key) for key in (
                    'arguments', 'optimizer_configs_by_client', 'scheduler', 'objective',
                    'precision', 'checkpoint_policy', 'experiment_metadata', 'experiment_fingerprint',
                    'environment', 'dataset_counts', 'source_sha256')}
                actual[str(job['fold'])]['config_file'] = str(path)
        configs[alg] = {'label': label, 'family': family, 'role': role,
                        'planned_arguments_by_fold': {str(t['fold']): vars(resolved_arguments(t)) for t in jobs},
                        'planned_optimizer': recipe, 'actual_configs': actual}
        done = sum(t['status'] in ('completed', 'completed_existing') for t in jobs)
        lr = f"{recipe['lr']:g}" + (f" / MLP {recipe['mlp_lr']:g}" if 'mlp_lr' in recipe else '')
        rows.append(f"| {label} | {recipe['optimizer']} | {lr} | {recipe['weight_decay']:g} | {recipe['scheduler']} | {done}/{folds} |")
    write_json(directory / 'hyperparameters.json', {'updated_at_utc': now(), 'methods': configs})
    atomic_text(directory / 'hyperparameters.md', '\n'.join(rows) + '\n')


def run(args):
    args.save_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.save_dir / 'suite.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A suite supervisor already owns this output directory')
    previous = None
    status_path = args.save_dir / 'suite_status.json'
    if args.adopt:
        previous = json.loads(status_path.read_text())
    dataset = getattr(args, 'dataset', 'isic')
    launcher, _, _ = DATASETS[dataset]
    if dataset == 'isic':
        migrate_flat_fedavg(args.save_dir)
    tasks = create_plan(args)
    state = {'supervisor_pid': os.getpid(), 'started_at_utc': now(), 'status': 'prepared',
             'gpus': args.gpus.split(','), 'seed': args.seed, 'data_root': str(args.data_root),
             'save_dir': str(args.save_dir), 'dataset': dataset, 'plan_source': launcher,
             'queue_order': 'fold then method; one training process per GPU'}
    active = {}
    if previous:
        state['adopted_from_supervisor'] = previous['supervisor_pid']
        by_id = {t['id']: t for t in previous['tasks']}
        for task in tasks:
            old = by_id.get(task['id'], {})
            if old.get('status') == 'running' and task['status'] != 'completed_existing':
                if old.get('command') != task['command'] or old['gpu'] not in state['gpus']:
                    raise ValueError('Cannot adopt a different command or GPU assignment')
                task.update(old)
                process = AdoptedProcess(task)
                stream = open(task['log'], 'a', buffering=1)
                if task['gpu'] in active:
                    raise ValueError('Multiple existing training processes on one GPU')
                active[task['gpu']] = (process, task, stream)
                task['adopted_at_utc'] = now()
            elif old.get('status') == 'failed':
                task['previous_attempts'] = [old]
        print(f'Adopted {len(active)} running folds; failed folds queued again.', flush=True)
    write_json(args.save_dir / 'suite_plan.json', dict(state, tasks=tasks))
    report(args.save_dir, tasks, args.seed, state)
    if args.prepare:
        print(f"Prepared {len(tasks)} folds; {sum(t['status']=='completed_existing' for t in tasks)} completed folds reused.", flush=True)
        return
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    state['status'] = 'running'
    last_report = 0.
    try:
        while True:
            changed = False
            for gpu, (process, task, stream) in list(active.items()):
                code = process.poll()
                if code is not None:
                    task.update(returncode=code if task.get('exit_code_observed', True) else None,
                                finished_at_utc=now(), status='failed')
                    try:
                        if code == 0 and matching_completed(task):
                            task['status'] = 'completed'
                    except (ValueError, OSError) as error:
                        task['error'] = str(error)
                    stream.close()
                    del active[gpu]
                    print(f"{task['status'].upper()} {task['id']} GPU={gpu} exit={code}", flush=True)
                    changed = True
            if not stop:
                for gpu in state['gpus']:
                    if gpu in active:
                        continue
                    task = next((t for t in tasks if t['status'] == 'pending'), None)
                    if task is None:
                        break
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1',
                               TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                               OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
                    stream = open(task['log'], 'a', buffering=1)
                    stream.write(f"\n[suite start {now()}] GPU={gpu}\n")
                    process = subprocess.Popen(task['command'], cwd=ROOT, env=env,
                                               stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                    task.update(status='running', gpu=gpu, pid=process.pid, started_at_utc=now())
                    active[gpu] = (process, task, stream)
                    print(f"START {task['id']} GPU={gpu} PID={process.pid}", flush=True)
                    changed = True
            if changed or time.monotonic() - last_report >= 60:
                report(args.save_dir, tasks, args.seed, state)
                last_report = time.monotonic()
            if stop or not active:
                break
            time.sleep(5)
    finally:
        for process, task, stream in active.values():
            process.terminate()
            task['status'] = 'interrupted'
            stream.close()
        state['status'] = 'interrupted' if stop or active else ('failed' if any(t['status']=='failed' for t in tasks) else 'completed')
        state['finished_at_utc'] = now()
        report(args.save_dir, tasks, args.seed, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default='isic')
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--save-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--adopt', action='store_true',
                        help='Adopt verified live task PIDs after a supervisor-only restart')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true', help='Organize files and write the plan, without training')
    mode.add_argument('--detach', action='store_true', help='Start a persistent background supervisor')
    args = parser.parse_args()
    args.save_dir = args.save_dir.resolve()
    args.data_root = args.data_root.resolve()
    if args.detach:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()),
                   *[item for item in sys.argv[1:] if item != '--detach']]
        with (args.save_dir / 'suite.log').open('a') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Supervisor started: PID={process.pid}, log={args.save_dir / "suite.log"}', flush=True)
    else:
        run(args)


if __name__ == '__main__':
    main()
