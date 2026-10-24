#!/usr/bin/env python3
"""Prepare/run FedSA with the recorded FedAvg+LoRA recipe, in a new directory.

The supervisor waits for the earlier precision experiment and a free GPU slot.
Training starts from pretrained weights, using the original 200-round cosine
horizon, evaluation cadence and early stopping. Baseline artifacts are frozen.
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from util.vlm.legacy_reporting import now, read_json, write_json, write_text, summarize_method, sample_gpu


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(options):
    from util.vlm.legacy import parse_args
    from alg.VLM.fedsalora_vlm import fedsa_config
    root = options.root
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'launch.json').exists():
        raise FileExistsError('Already prepared; run with --mode run')
    configs = list(options.baseline.glob('*_config.json'))
    if len(configs) != 1:
        raise ValueError('Expected exactly one baseline config')
    source = read_json(configs[0])['arguments']
    if source['alg'] != 'fedavglora_vlm' or not source['fp16']:
        raise ValueError('Expected the completed BF16 FedAvg+LoRA experiment')
    baseline = root / 'baseline'
    baseline.mkdir(exist_ok=True)
    for pattern in ('*_config.json', '*_metrics.csv', '*_loss.csv', '*_result.txt', 'summary.json'):
        for path in options.baseline.glob(pattern):
            shutil.copyfile(path, baseline / path.name)
    fields = ('model_name', 'root_dir', 'seed', 'batch', 'iters', 'local_epochs',
              'eval_every', 'checkpoint_every', 'patience', 'min_train_rounds', 'min_delta',
              'lr', 'lora_r', 'lora_alpha', 'lora_dropout', 'lora_eta_min',
              'weight_decay', 'adam_beta1', 'adam_beta2', 'adam_epsilon',
              'warmup_ratio', 'max_new_tokens')
    argv = ['--alg', 'fedsalora_vlm', '--fedsa_recipe', 'fedavg_lora',
            '--fedsa_update_precision', 'bf16', '--save_path', str(root / 'fedsalora_vlm'), '--resume']
    for field in fields:
        argv.extend(['--' + field, str(source[field])])
    for field in ('split_dir', 'unseen_client_id'):
        if source.get(field) is not None:argv.extend(['--' + field, str(source[field])])
    args = parse_args(argv)
    # Audit all recorded settings, including settings unused by this method.
    allowed = {'alg', 'save_path', 'vlm_mode', 'fedsa_recipe'}
    differences = {}
    for key, value in source.items():
        if hasattr(args, key) and getattr(args, key) != value:
            differences[key] = {'baseline': value, 'matched_fedsa': getattr(args, key)}
    if set(differences) - allowed:
        raise ValueError(f'Unintended baseline configuration differences: {differences}')
    args.n_clients = source['n_clients']
    args.train_sample_counts = source['train_sample_counts']
    code = root / 'provenance' / 'code'
    paths = [PROJECT / 'util/vlm/legacy.py']
    for folder in ('alg', 'network', 'util', 'datautil', 'tools'):
        paths.extend((PROJECT / folder).rglob('*.py'))
    hashes = {}
    for path in paths:
        relative = path.relative_to(PROJECT)
        target = code / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(relative)] = sha256(target)
    write_json(root / 'provenance' / 'source_sha256.json', hashes)
    (root / 'provenance' / 'git_diff.patch').write_bytes(subprocess.check_output(['git', 'diff'], cwd=PROJECT))
    (root / 'provenance' / 'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    environment = read_json(options.baseline / 'launch.json')['environment']
    environment.pop('VLM_SAVE_DIR', None)
    environment.update(CUDA_VISIBLE_DEVICES=options.gpu, PYTHONUNBUFFERED='1')
    command = [sys.executable, '-u', '-c', 'from util.vlm.legacy import main; main()', *argv]
    launch = {
        'created_utc': now(), 'command': command, 'environment': environment,
        'gpu': options.gpu, 'minimum_free_mib': 40960,
        'wait_for': str(options.wait_for.resolve()) if options.wait_for else None,
        'source_baseline': str(options.baseline.resolve()),
        'baseline_sha256': {p.name: sha256(p) for p in baseline.iterdir()},
        'resolved_arguments': vars(args), 'recipe': fedsa_config(args),
        'baseline_argument_differences': differences,
        'initialization': 'pretrained model, seed 0; no trained checkpoint warm start',
        'comparison': 'same local model/optimizer recipe; FedSA private B and mean B evaluation',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip(),
    }
    write_json(root / 'launch.json', launch)
    write_json(root / 'status.json', {'status': 'prepared', 'updated_utc': now()})
    (root / 'README.md').write_text(
        '# FedSA：匹配 FedAvg+LoRA 配置的对照\n\n'
        '从相同 LLaVA-Med 预训练模型和 seed=0 重新初始化；不加载训练后的 FedAvg 权重或 r8 FedSA 断点。\n\n'
        '| 参数 | 本次 FedSA / FedAvg+LoRA 基准 |\n|---|---|\n'
        '| 模型/参数精度 | BF16 |\n| 优化器 | AdamW，beta=(0.9,0.999)，eps=1e-8 |\n'
        '| 学习率 / weight decay | 2e-4 / 0.01 |\n| r / alpha / dropout | 16 / 1 / 0.25 |\n'
        '| LoRA 缩放 | alpha/sqrt(r)=0.25 |\n'
        '| 调度 | 按客户端累计更新数的 cosine，200轮周期，eta_min=1e-6，无 warmup |\n'
        '| 本地训练 | batch=16，每轮完整1 epoch，6个客户端 |\n'
        '| 预算与早停 | 最多200轮，至少50轮；patience=8次评估，min_delta=0.001 |\n'
        '| 保存与评估 | 每5轮完整评估并保存最佳；每10轮及结束/早停保存恢复断点；每轮loss |\n\n'
        '优化器及调度器状态按客户端保留并恢复，与 FedAvg+LoRA 相同。FedSA 聚合机制不变：'
        '只共享按样本量加权的 A/Projector，保留私有 B；G/U 采用客户端 B 的算术平均。'
        '这是 FedSA 的配置消融，不是原论文默认 SGD 配方，也不能把多项联合修改归因于某一个超参数。\n\n'
        'baseline/ 冻结已完成 FedAvg+LoRA 的配置及结果；fedsalora_vlm/ 保存新实验的配置、权重、'
        '逐轮loss、曲线、EM-ACC和资源记录。comparison.csv/json 比较各自按验证集选出的最佳模型；'
        'validation_by_round.csv 对比同轮验证集，未评估测试指标留空。新实验尚未完成时汇总标记为 running。\n'
        '通信量到最佳轮和整个运行累计值分别记录；显存使用各进程训练阶段 PyTorch 峰值。'
        'gpu.csv 为整卡占用，包含并行正式实验，耗时也受同卡竞争影响。\n\n'
        '启动器先等待精度对照退出及至少40 GiB空闲显存，再自动执行冻结源码；status.json 记录排队原因。\n')
    print(json.dumps({'root': str(root), 'command': command, 'recipe': launch['recipe']}, indent=2))


def dependent_processes(directory):
    if not directory:
        return []
    status = read_json(Path(directory) / 'status.json')
    candidates = [status.get('supervisor_pid')] + [j.get('pid') for j in status.get('jobs', [])]
    live = []
    for pid in candidates:
        try:
            cmdline = Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0', b' ').decode()
            if str(directory) in cmdline:
                live.append(pid)
        except (OSError, TypeError, ValueError):
            pass
    return live


def free_memory(gpu):
    result = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=memory.free',
                                      '--format=csv,noheader,nounits'], text=True, timeout=10)
    return int(result.strip())


def refresh(root, status):
    directory = root / 'fedsalora_vlm'
    job = {'algorithm': 'fedsalora_vlm', 'group': 'LoRA', 'role': 'P',
           'method': 'FedSA + FedAvg LoRA recipe', 'status': status}
    current = summarize_method(directory, job)
    baseline = read_json(root / 'baseline' / 'summary.json')
    columns = ['method', 'status', 'best_round', 'G', 'P', 'U', 'O', 'validation_X', 'Params',
               'communication_to_best_bytes', 'communication_total_bytes', 'training_peak_memory_bytes']
    write_json(root / 'comparison.json', {
        'updated_utc': now(), 'selection': 'best validation X=(G_val+P_val)/2 for each method',
        'baseline': baseline, 'matched_fedsa': current,
        'metric_units': 'EM-ACC fractions; running comparison is provisional',
    })
    output = io.StringIO()
    writer = csv.DictWriter(output, columns, extrasaction='ignore')
    writer.writeheader()
    writer.writerows([baseline, current])
    write_text(root / 'comparison.csv', output.getvalue())
    baseline_paths = list((root / 'baseline').glob('*_metrics.csv'))
    matched_paths = list(directory.glob('*_metrics.csv'))
    if baseline_paths and matched_paths:
        with baseline_paths[0].open() as stream:
            base = {r['round']: r for r in csv.DictReader(stream)}
        with matched_paths[0].open() as stream:
            rows = list(csv.DictReader(stream))
        output = io.StringIO()
        writer = csv.writer(output)
        metrics = ('G_val', 'P_val', 'X_val')
        writer.writerow(['round', *['FedAvg_' + k for k in metrics],
                         *['FedSA_' + k for k in metrics], *['difference_' + k for k in metrics]])
        for row in rows:
            ref = base.get(row['round'])
            if ref:
                writer.writerow([row['round'], *[ref[k] for k in metrics], *[row[k] for k in metrics],
                                 *[float(row[k]) - float(ref[k]) for k in metrics]])
        write_text(root / 'validation_by_round.csv', output.getvalue())


def run(root):
    lock = (root / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launch = read_json(root / 'launch.json')
    previous = read_json(root / 'status.json')
    if previous.get('status') == 'completed':
        return
    pid = previous.get('trainer_pid')
    if pid and Path(f'/proc/{pid}/cmdline').exists():
        if str(root).encode() in Path(f'/proc/{pid}/cmdline').read_bytes():
            raise RuntimeError('Trainer already alive; refusing duplicate')
    code = root / 'provenance' / 'code'
    for relative, digest in read_json(root / 'provenance' / 'source_sha256.json').items():
        if sha256(code / relative) != digest:
            raise ValueError(f'Frozen code changed: {relative}')
    for relative, digest in launch['baseline_sha256'].items():
        if sha256(root / 'baseline' / relative) != digest:
            raise ValueError(f'Frozen baseline changed: {relative}')
    state = {'supervisor_pid': os.getpid(), 'started_utc': now(), 'status': 'waiting'}
    directory = root / 'fedsalora_vlm'
    directory.mkdir(exist_ok=True)
    while True:
        live = dependent_processes(launch['wait_for'])
        available = free_memory(launch['gpu'])
        state.update(updated_utc=now(), waiting_for_pids=live, free_memory_mib=available,
                     reason='precision experiment running' if live else 'waiting for 40 GiB free GPU memory')
        write_json(root / 'status.json', state)
        refresh(root, 'waiting')
        if not live and available >= launch['minimum_free_mib']:
            break
        time.sleep(30)
    with (directory / 'train.log').open('a') as log:
        process = subprocess.Popen(launch['command'], cwd=code,
                                   env={**os.environ, **launch['environment']}, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        state.update(status='running', trainer_pid=process.pid, training_started_utc=now(), reason=None)
        write_json(root / 'status.json', state)
        print(f'{now()} START FedSA matched recipe pid={process.pid}', flush=True)
        while True:
            sample_gpu(directory, launch['gpu'])
            refresh(root, 'running')
            try:
                result = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                pass
    required = ('*_config.json', '*_last.pth', '*_result.txt', '*_metrics.csv', '*_loss.csv', '*_loss.png')
    missing = [p for p in required if not list(directory.glob(p))]
    state.update(status='completed' if result == 0 and not missing else 'failed',
                 exit_code=result, missing_artifacts=missing, ended_utc=now())
    write_json(root / 'status.json', state)
    refresh(root, state['status'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'run'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--wait-for', type=Path)
    parser.add_argument('--gpu', default='0')
    options = parser.parse_args()
    options.root = options.root.resolve()
    if options.mode == 'prepare':
        if options.baseline is None:
            parser.error('prepare requires --baseline')
        prepare(options)
    else:
        run(options.root)


if __name__ == '__main__':
    main()
