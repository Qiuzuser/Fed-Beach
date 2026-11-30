#!/usr/bin/env python3
"""Freeze a FedSA recovery checkpoint and run paired five-round continuations.

Use --mode prepare first, then --mode run in a detached process. The original
experiment is read only. Workers execute a frozen source copy and have separate
logs/checkpoints. FP32 changes master updates/storage, not BF16 model compute.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(options):
    import torch
    from util.vlm.evaluation import _fingerprint
    root = options.root
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise FileExistsError('Already prepared; use --mode run to continue')
    if not options.source or not options.config:
        raise ValueError('prepare needs --source and --config')
    configuration = read_json(options.config)
    args = SimpleNamespace(**configuration['arguments'])
    if args.alg != 'fedsalora_vlm' or not args.fp16:
        raise ValueError('Requires an existing BF16 FedSA experiment')
    source = root / 'input_checkpoint.pth'
    before = options.source.stat()
    shutil.copyfile(options.source, source)
    after = options.source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Source changed while copying; prepare a fresh directory')
    ckpt = torch.load(source, map_location='cpu', weights_only=False)
    if ckpt['experiment_fingerprint'] != _fingerprint(args):
        raise ValueError('Source checkpoint and config recipes differ')
    start = ckpt['completed_round']
    if start % args.eval_every or options.rounds != args.eval_every:
        raise ValueError('Pair starts after an evaluation and ends at the next evaluation')
    if any(v.dtype != torch.bfloat16 for s in
           ckpt['client_adapters'] + [ckpt['server_adapter']] for v in s.values()):
        raise ValueError('Expected BF16 source parameter snapshots')
    write_json(root / 'source_config.json', configuration)
    code = root / 'provenance' / 'code'
    hashes = {}
    files = [PROJECT / 'util/vlm/legacy.py']
    for folder in ('alg', 'network', 'util', 'datautil', 'tools'):
        files.extend((PROJECT / folder).rglob('*.py'))
    for path in files:
        relative = path.relative_to(PROJECT)
        dest = code / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        hashes[str(relative)] = sha256(dest)
    write_json(root / 'provenance' / 'code_sha256.json', hashes)
    (root / 'provenance' / 'git_diff.patch').write_bytes(
        subprocess.check_output(['git', 'diff'], cwd=PROJECT))
    (root / 'provenance' / 'pip_freeze.txt').write_bytes(
        subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    manifest = {
        'created_utc': now(), 'source_path': str(options.source),
        'source_sha256': sha256(source), 'source_round': start,
        'end_round': start + options.rounds, 'additional_rounds': options.rounds,
        'source_fingerprint': ckpt['experiment_fingerprint'],
        'source_efficiency': ckpt['efficiency'],
        'source_validation': {k: ckpt.get(k) for k in ('G_val', 'P_val', 'X_val')},
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip(),
        'worker_script': str(code / Path(__file__).resolve().relative_to(PROJECT)),
        'branch_order': ['fp32', 'bf16'], 'gpu': options.gpu,
        'interpretation': 'paired continuation; not training from initialization',
        'compute_dtype': 'bfloat16 in both branches, including gradients',
        'changed': 'SGD master update and client/server snapshot dtype only',
        'selection': 'fixed endpoint; full validation and fixed endpoint test, no test tuning',
        'efficiency_scope': 'incremental continuation only; source cumulative costs recorded separately',
        'memory_scope': 'PyTorch per-process allocated peak; gpu.csv is whole device including formal job',
    }
    write_json(root / 'manifest.json', manifest)
    (root / 'README.md').write_text(
        '# FedSA BF16 / FP32 参数更新对照\n\n'
        f'从同一第 {start} 轮恢复断点，各续训 {options.rounds} 个完整通信轮，结束于第 {start + options.rounds} 轮。\n\n'
        '这是一项断点续训诊断，不能当作从初始化开始的完整 FP32 实验。\n'
        '两组都使用 BF16 前向、反向和梯度；FP32 组使用持久 FP32 主权重执行 SGD，'
        '再同步到 BF16 计算副本，客户端/服务器保存及传输 FP32 参数。聚合规则不变。\n\n'
        '固定相同源权重、RNG、数据、客户端顺序及超参数；每轮记录 loss、采样顺序校验和、RNG 校验和。'
        '每 10 轮及结束保存恢复断点，每 5 轮完整评估。本次只有一个评估点，best 权重即固定终点权重。\n'
        '评估为 Open Recall / Closed Acc / 题数加权 All：G/P 使用本折三个源数据集测试集的宏平均，U 使用完整留出数据集；'
        'O=(G+P+U)/3。验证集 G_val/P_val 与测试集 G/P 分开记录。\n\n'
        'fp32/ 和 bf16/ 各自保存 config、recipe、checkpoint、loss.csv/png、metrics.csv、日志与资源记录；'
        '完成后 comparison.json/csv 和 loss_comparison.png 汇总差值。通信量只计本次续训，'
        '源实验累计成本在 manifest.json 单独保留。FP32 参数传输占用是 BF16 的两倍。\n'
        '显存比较采用各进程 PyTorch 峰值；gpu.csv 包含同卡正式实验，耗时也受竞争影响。\n')
    print(json.dumps(manifest, indent=2), flush=True)


def load_worker(root, precision):
    import numpy as np
    import torch
    from alg.VLM.fedsalora_vlm import fedsalora_vlm
    from datautil.vlm.prepare_data_vlm import fed_vqa_vlm
    manifest = read_json(root / 'manifest.json')
    if sha256(root / 'input_checkpoint.pth') != manifest['source_sha256']:
        raise ValueError('Frozen checkpoint hash mismatch')
    args = SimpleNamespace(**read_json(root / 'source_config.json')['arguments'])
    args.fedsa_update_precision = precision
    args.save_path = str(root / precision)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train, val, test = fed_vqa_vlm(args)
    if [len(loader.dataset) for loader in train] != args.train_sample_counts:
        raise ValueError('Source and continuation client sample counts differ')
    alg = fedsalora_vlm(args)
    ckpt = torch.load(root / 'input_checkpoint.pth', map_location='cpu', weights_only=False)
    # Explicit warm start conversion, not a silent cross-precision resume.
    convert = lambda s: {k: (v.float() if precision == 'fp32' else v.clone()) for k, v in s.items()}
    alg.load_server_adapter(convert(ckpt['server_adapter']))
    for cid, state in enumerate(ckpt['client_adapters']):
        alg.load_client_adapter(cid, convert(state))
    training_state = copy.deepcopy(ckpt['training_state'])
    from alg.VLM.fedsalora_vlm import FEDSA_PROTOCOL
    if training_state['version'] != FEDSA_PROTOCOL:
        raise ValueError('Source must use the original BF16 FedSA protocol')
    training_state['version'] = alg.training_protocol
    alg.load_training_state_dict(training_state)  # Restore AFTER all initialization.
    alg.early_stop_ref = None  # Pilot has one fixed evaluation endpoint.
    return args, alg, train, val, test, manifest


def preflight(root):
    import torch
    from util.vlm.fp32_sgd import FP32MasterSGD
    args, alg, train, _, _, manifest = load_worker(root, 'fp32')
    alg._load_client_to_gpu(0, 0)
    model = alg.gpu_models[0]
    params = alg._snapshot_parameters(model, alg.client_adapters[0])
    opt = alg.gpu_optimizers[0]
    for k, p in params.items():
        assert p.dtype == torch.bfloat16
        assert torch.equal(p.detach().cpu(), alg.client_adapters[0][k].bfloat16())
    images, questions, answers = next(iter(train[0]))
    model.hf_model.train()
    opt.zero_grad()
    loss = model.forward_loss(images, questions, answers, 'cuda:0')
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite preflight loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(params.values()), float('inf'), error_if_nonfinite=True)
    # Use the exact SAME gradients for the paired update check.
    initial = {k: p.detach().cpu().clone() for k, p in params.items()}
    grads = {k: None if p.grad is None else p.grad.detach().cpu().clone() for k, p in params.items()}
    opt.step()
    masters = opt.master_weights(params)
    counts = {tag: {'total': 0, 'bf16_changed': 0, 'fp32_changed': 0} for tag in ('lora_A', 'lora_B', 'mm_projector')}
    for k, value in initial.items():
        if grads[k] is None:
            continue
        bf = torch.nn.Parameter(value.clone())
        fp = torch.nn.Parameter(value.float())
        bf.grad, fp.grad = grads[k], grads[k].float()
        torch.optim.SGD([bf], lr=args.lr, weight_decay=args.weight_decay).step()
        torch.optim.SGD([fp], lr=args.lr, weight_decay=args.weight_decay).step()
        torch.testing.assert_close(masters[k], fp, rtol=0, atol=0)
        torch.testing.assert_close(params[k].cpu(), fp.bfloat16(), rtol=0, atol=0)
        tag = next(t for t in counts if t in k)
        counts[tag]['total'] += value.numel()
        counts[tag]['bf16_changed'] += int((bf != value).sum())
        counts[tag]['fp32_changed'] += int((fp != value.float()).sum())
    alg._save_client_from_gpu(0, 0)
    alg._load_client_to_gpu(1, 0)
    alg._load_client_to_gpu(0, 0)
    restored = alg.gpu_optimizers[0].master_weights(params)
    for k in masters:
        torch.testing.assert_close(restored[k], masters[k], rtol=0, atol=0)
    write_json(root / 'preflight.json', {
        'passed': True, 'utc': now(), 'loss': float(loss), 'batch': len(images),
        'source_round': manifest['source_round'], 'gradient_update_counts': counts,
        'checks': ['BF16 initial compute weights identical', 'FP32 SGD equals reference for identical real gradients',
                   'BF16 model copy equals rounded master', 'client switch preserves all FP32 residuals'],
        'accuracy_claim': None,
    })
    print('Real-batch precision preflight passed', flush=True)


class AuditedSampler:
    """Observe original sampler indices without changing its RNG consumption."""
    def __init__(self, sampler):
        self.sampler = sampler
        self.digest = hashlib.sha256()
        self.count = 0

    def __iter__(self):
        self.digest = hashlib.sha256()
        self.count = 0
        for index in self.sampler:
            self.digest.update(int(index).to_bytes(8, 'little'))
            self.count += 1
            yield index

    def __len__(self):
        return len(self.sampler)


def branch(root, precision):
    import torch
    from alg.VLM.fedsalora_vlm import fedsa_config
    from util.vlm.legacy import _parallel_train_round, _log_train_loss, _plot_loss_curve, _record_round_progress
    from util.vlm.evaluation import load_vlm_resume, save_vlm_last_checkpoint, evalandprint_vlm
    directory = root / precision
    directory.mkdir(exist_ok=True)
    lock = (directory / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (directory / 'result.json').exists():
        return
    args, alg, train, val, test, manifest = load_worker(root, precision)
    save_path = str(directory / 'fedsa.pth')
    resumed = load_vlm_resume(alg, save_path)
    start = resumed['start_iter'] if resumed else manifest['source_round']
    endpoint = manifest['end_round']
    if not manifest['source_round'] <= start <= endpoint:
        raise ValueError('Continuation checkpoint round outside paired budget')
    write_json(directory / 'config.json', {
        'arguments': {k: v for k, v in vars(args).items() if k != 'unseen_data'},
        'recipe': fedsa_config(args), 'source_sha256': manifest['source_sha256'],
        'source_round': manifest['source_round'], 'end_round': endpoint,
        'warm_start_conversion': precision == 'fp32',
        'data_sha256': [hashlib.sha256(json.dumps(loader.dataset.records, sort_keys=True).encode()).hexdigest()
                        for loader in train + val + test],
    })
    samplers = []
    for loader in train:
        sampler = AuditedSampler(loader.batch_sampler.sampler)
        loader.batch_sampler.sampler = sampler
        samplers.append(sampler)
    # Discard only this pilot's uncheckpointed log tail after an interruption.
    loss_path = directory / 'fedsa_loss.csv'
    if loss_path.exists():
        with loss_path.open() as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = [r for r in reader if int(r['round']) <= start]
        with loss_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
    audit_path = directory / 'round_audit.json'
    audit = read_json(audit_path) if audit_path.exists() else []
    audit = [r for r in audit if r['round'] <= start]
    started = time.monotonic()
    for index in range(start, endpoint):
        round_started = time.monotonic()
        print(f'[{precision}] Round {index + 1}/{endpoint}', flush=True)
        losses = _parallel_train_round(alg, train, index, args.n_clients, args.local_epochs)
        alg.server_aggre()
        _log_train_loss(save_path, index, losses, args.n_clients)
        _plot_loss_curve(save_path, f'FedSA {precision} master updates')
        rng = alg.training_state_dict()['rng']
        audit.append({'round': index + 1, 'sampler_sha256': [s.digest.hexdigest() for s in samplers],
                      'samples': [s.count for s in samplers],
                      'torch_rng_sha256': hashlib.sha256(rng['torch'].numpy().tobytes()).hexdigest(),
                      'cuda_rng_sha256': [hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in rng['cuda']]})
        write_json(audit_path, audit)
        _record_round_progress(save_path, alg, index + 1, time.monotonic() - round_started, 'trained')
        if (index + 1) % args.checkpoint_every == 0 or index + 1 == endpoint:
            save_vlm_last_checkpoint(alg, save_path, index + 1, None, {}, 0)
    print(f'[{precision}] Full validation and fixed endpoint G/P/U evaluation', flush=True)
    evalandprint_vlm(args, alg, train, val, test, save_path, None, {}, endpoint - 1, False, 0, save_latest=True)
    ckpt = torch.load(save_path, map_location='cpu', weights_only=False)
    result = {k: ckpt[k] for k in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar', 'efficiency')}
    result.update(precision=precision, source_round=manifest['source_round'], end_round=endpoint,
                  additional_rounds=manifest['additional_rounds'], source_sha256=manifest['source_sha256'],
                  elapsed_seconds_this_process=time.monotonic() - started, completed_utc=now())
    write_json(directory / 'result.json', result)
    _record_round_progress(save_path, alg, endpoint, time.monotonic() - started, 'completed')
    print(json.dumps(result, indent=2), flush=True)


def summarize(root):
    results = {p: read_json(root / p / 'result.json') for p in ('bf16', 'fp32')}
    audits = {p: read_json(root / p / 'round_audit.json') for p in results}
    configs = {p: read_json(root / p / 'config.json') for p in results}
    paired = (audits['bf16'] == audits['fp32'] and
              configs['bf16']['data_sha256'] == configs['fp32']['data_sha256'] and
              results['bf16']['source_sha256'] == results['fp32']['source_sha256'])
    metrics = ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar')
    delta = {k: results['fp32'][k] - results['bf16'][k] for k in metrics}
    write_json(root / 'comparison.json', {
        'paired_data_order_and_rng_verified': paired, 'results': results,
        'fp32_minus_bf16': delta, 'scope': 'fixed five-round continuation, single seed',
    })
    with (root / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['precision', *metrics, 'rounds', 'params', 'communication_bytes', 'peak_memory_bytes'])
        for precision, result in results.items():
            eff = result['efficiency']
            writer.writerow([precision, *[result[k] for k in metrics], result['additional_rounds'],
                             f'{eff["trainable_params"] / 1e6:.1f}M({eff["trainable_percentage"]:.2f}%)',
                             eff['communication_bytes'], eff['peak_memory_bytes']])
        writer.writerow(['fp32_minus_bf16', *[delta[k] for k in metrics]])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for precision in results:
        with (root / precision / 'fedsa_loss.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        plt.plot([int(r['round']) for r in rows], [float(r['train_loss_mean']) for r in rows],
                 marker='o', label=precision.upper() + ' updates')
    plt.xlabel('Communication round')
    plt.ylabel('Mean client training loss')
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(root / 'loss_comparison.png', dpi=160)
    plt.close()
    if not paired:
        raise RuntimeError('Pairing audit failed; do not interpret as precision-only evidence')


def run(root):
    from util.vlm.legacy_reporting import sample_gpu
    lock = (root / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read_json(root / 'manifest.json')
    state = {'supervisor_pid': os.getpid(), 'started_utc': now(), 'jobs': []}
    phases = ['preflight', *manifest['branch_order']]
    for phase in phases:
        output = root / ('preflight.json' if phase == 'preflight' else phase + '/result.json')
        if output.exists():
            state['jobs'].append({'phase': phase, 'status': 'completed'})
            continue
        directory = root if phase == 'preflight' else root / phase
        directory.mkdir(exist_ok=True)
        command = [sys.executable, '-u', manifest['worker_script'], '--root', str(root),
                   '--mode', 'preflight' if phase == 'preflight' else 'branch']
        if phase != 'preflight':
            command.extend(['--precision', phase])
        with (directory / ('preflight.log' if phase == 'preflight' else 'train.log')).open('a') as log:
            process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            job = {'phase': phase, 'status': 'running', 'pid': process.pid,
                   'command': command, 'started_utc': now()}
            state['jobs'].append(job)
            write_json(root / 'status.json', state)
            print(f'{now()} START {phase} pid={process.pid}', flush=True)
            while True:
                sample_gpu(directory, manifest['gpu'])
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
        job.update(status='completed' if code == 0 and output.exists() else 'failed',
                   exit_code=code, ended_utc=now())
        write_json(root / 'status.json', state)
        if job['status'] != 'completed':
            raise RuntimeError(f'{phase} failed; see its log')
    summarize(root)
    state.update(status='completed', ended_utc=now())
    write_json(root / 'status.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'preflight', 'run', 'branch'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--precision', choices=('bf16', 'fp32'))
    options = parser.parse_args()
    options.root = options.root.resolve()
    if options.mode == 'prepare':
        prepare(options)
    elif options.mode == 'preflight':
        preflight(options.root)
    elif options.mode == 'branch':
        if options.precision is None:
            parser.error('branch requires --precision')
        branch(options.root, options.precision)
    else:
        run(options.root)


if __name__ == '__main__':
    main()
