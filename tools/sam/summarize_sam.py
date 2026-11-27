#!/usr/bin/env python3
"""汇总 SAM 留一实验，生成 Markdown 表。

读取 main_sam.py 写出的 {save_dir}/{alg}/{alg}_unseen{N}_seed{S}_result.json；还没写出结果的折
从 *_evals.jsonl 读当前进度。可以在训练过程中反复运行，每次覆盖输出。

    python tools/sam/summarize_sam.py --save_dir ./result/SAM/nuclei_70_10_20
    python tools/sam/summarize_sam.py --save_dir ./result/SAM/nuclei_70_10_20 --print

各列口径（BENCHMARK_PROTOCOL.md）：A_G/A_P/A_U/O 是验证 X 最大那一轮的测试值；跨折报告
mean±std（总体标准差）。Best Round 为达到最佳验证 X 的轮次，Actual Rounds 为实际训练轮数；
Params 为可训练参数量及占原版完整 SAM 的比例；Comm. 为全部可见客户端上下行总量，
分别统计到最佳轮和到停止；Memory 为客户端训练阶段峰值已分配显存。
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path
from statistics import mean, pstdev

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datautil.sam.nuclei_split import CLIENTS, DEFAULT_RESULT_DIR
from util.sam.efficiency import format_params
from util.sam.protocol import (PROMPT_METHODS, ADAPTER_METHODS, SELECTIVE_METHODS,
                                        RETIRED_SELECTIVE_METHODS, RETIRED_ADAPTER_METHODS)

# (alg, 表中名称)；新增方法时在这里登记顺序，未登记的方法排在后面、用 alg 名显示
METHOD_ORDER = [
    ('fedavg_sam', 'FedAvg (Full FT)'),
    ('fedavglora_sam', 'FedAvg + LoRA'),
    ('fedsalora_sam', 'FedSA-LoRA-SAM†'),
    ('FedSAv2', 'FedSAv2 (AdamW)'),
    ('fedpego_sam', 'FedAvg + PEGO-SAM†'),
    ('fedvpt_sam', 'FedVPT-SAM†'),
    ('ditto_prompt_sam', 'Ditto–VPT-SAM†'),
    ('fedpgp_sam', 'FedPGP-SAM†'),
    ('trip_sam', 'TRIP-SAM†'),
    ('fedavgadapter_sam', 'FedAvg–AdapterSAM†'),
    ('ditto_sam', 'Ditto–AdapterSAM†'),
    ('fedsdaf_sam', 'FedSDAF-SAM†'),
    ('feddgga_sam', 'FedDG-GA–AdapterSAM†'),
    ('fedlastk_sam', 'FedLastK–SAM†'),
    ('fedavglateft_sam', 'FedAvg＋Late FT–SAM†'),
    ('fedspu_sam', 'FedSPU–SAM†'),
    ('fedspider_sam', 'FedAvg+SPIDER–SAM‡'),
    ('fedavggps_sam', 'FedAvg+GPS–SAM†'),
]
RUN_RE = re.compile(r'^(?P<alg>.+)_unseen(?P<fold>\d+)_seed(?P<seed>\d+)$')


def _label_protocol(record):
    return (record.get('label_protocol') or (record.get('protocol') or {}).get('labels')
            or ((record.get('data_split') or {}).get('labels') or {}).get('protocol'))


def _check_label_protocols(records):
    if len({_label_protocol(record) for record in records}) > 1:
        raise ValueError('Cannot mix SAM label protocols in one results table; use separate result directories')


def _check_model_protocols(records):
    identities = set()
    for record in records:
        model = record.get('model') or {}
        identities.add((model.get('backbone', 'sam'), model.get('checkpoint_sha256'),
                        model.get('input_normalization', 'unit'), model.get('implementation_sha256')))
    if len(identities) > 1:
        raise ValueError('Cannot mix backbones, checkpoint weights, normalization or implementation versions in one results table')


def _check_training_protocols(records):
    identities = set()
    prompt_versions = set()
    adapter_versions = set()
    selective_versions = set()
    optimization_rules = set()
    for record in records:
        protocol = record.get('training_protocol') or {}
        if protocol.get('recipe', '').startswith('sam_unified'):
            optimizer = protocol.get('optimizer') or {}
            optimization_rules.add(json.dumps({key: optimizer.get(key) for key in (
                'name', 'lr', 'betas', 'eps', 'weight_decay', 'schedule', 'min_lr',
                'lr_schedule', 'warmup', 'gradient_clipping')}, sort_keys=True))
        if protocol.get('recipe', '').startswith('sam_unified') and (
                record.get('alg') in PROMPT_METHODS or 'prompt' in protocol):
            prompt_versions.add((protocol.get('prompt') or {}).get('version'))
        if protocol.get('recipe', '').startswith('sam_unified') and (
                record.get('alg') in ADAPTER_METHODS or 'adapter' in protocol):
            adapter_versions.add((protocol.get('adapter') or {}).get('version'))
        if protocol.get('recipe', '').startswith('sam_unified') and (
                record.get('alg') in SELECTIVE_METHODS or 'selective' in protocol):
            selective_versions.add((protocol.get('selective') or {}).get('framework_version'))
        # Objectives/metrics intentionally differ between G/P/U methods under
        # the same objective-aware policy. Loss and selection *policies* do not.
        identities.add((protocol.get('recipe', 'legacy'),
                        protocol.get('selection_policy', 'balanced'),
                        protocol.get('base_loss', 'method_specific_legacy'),
                        protocol.get('pos_weight'),
                        json.dumps(protocol.get('loss'), sort_keys=True),
                        (protocol.get('communication') or {}).get('version'),
                        json.dumps(protocol.get('output'), sort_keys=True)))
    if len(identities) > 1:
        raise ValueError('Cannot mix training recipes, base losses, selection policies or communication versions in one results table')
    if len(optimization_rules) > 1:
        raise ValueError('Cannot mix unified optimizer or learning-rate schedules in one results table')
    if len(prompt_versions) > 1:
        raise ValueError('Cannot mix Prompt recipe versions in one results table')
    if len(adapter_versions) > 1:
        raise ValueError('Cannot mix Adapter recipe versions in one results table')
    if len(selective_versions) > 1:
        raise ValueError('Cannot mix Selective framework versions in one results table')


def _check_split_protocols(records):
    identities = set()
    for record in records:
        split = record.get('data_split') or {}
        protocol = (record.get('split_protocol') or split.get('protocol')
                    or (record.get('protocol') or {}).get('split'))
        fingerprint = record.get('split_fingerprint') or split.get('assignments_sha256')
        identities.add((protocol, fingerprint))
    known = {identity for identity in identities if identity[0] is not None}
    if len(known) > 1:
        raise ValueError('Cannot mix SAM split protocols or membership in one results table; use separate result directories')


def _runs(save_dir, seed, suffix):
    """[(alg, 留出客户端编号, 路径)]，文件名形如 {alg}_unseen{N}_seed{S}{suffix}。"""
    runs = []
    for path in sorted(glob.glob(os.path.join(save_dir, '*', '*' + suffix))):
        match = RUN_RE.match(os.path.basename(path)[:-len(suffix)])
        if (match is not None and int(match['seed']) == seed
                and match['alg'] not in (*RETIRED_SELECTIVE_METHODS, *RETIRED_ADAPTER_METHODS)):
            runs.append((match['alg'], int(match['fold']), path))
    return runs


def collect(save_dir, seed, methods=None):
    """{alg: {留出客户端编号: 结果}}，只含已写出 _result.json 的折。"""
    results = {}
    for alg, fold, path in _runs(save_dir, seed, '_result.json'):
        if methods is not None and alg not in methods:
            continue
        with open(path) as f:
            results.setdefault(alg, {})[fold] = json.load(f)
    _check_label_protocols([r for folds in results.values() for r in folds.values()])
    _check_split_protocols([r for folds in results.values() for r in folds.values()])
    _check_model_protocols([r for folds in results.values() for r in folds.values()])
    _check_training_protocols([r for folds in results.values() for r in folds.values()])
    return results


def collect_progress(save_dir, seed, results, methods=None):
    """还在训练的折：[(alg, 留出客户端编号, 已完成轮数, 最近一次评估, 目前最佳评估)]。"""
    rows = []
    records = [r for folds in results.values() for r in folds.values()]
    for alg, fold, path in _runs(save_dir, seed, '_evals.jsonl'):
        if methods is not None and alg not in methods:
            continue
        if fold in results.get(alg, {}):
            continue
        with open(path) as f:
            evals = [json.loads(line) for line in f if line.strip()]
        records.extend({'alg': alg, **row} for row in evals)
        rounds_path = path[:-len('_evals.jsonl')] + '_rounds.jsonl'
        with open(rounds_path) as f:
            completed = sum(1 for line in f if line.strip())
        # max 取第一次出现的最大值，与“严格新高才更新最佳”一致
        best = max(evals, key=lambda e: e['X_val']) if evals else None
        rows.append((alg, fold, completed, evals[-1] if evals else None, best))
    _check_label_protocols(records)
    _check_split_protocols(records)
    _check_model_protocols(records)
    _check_training_protocols(records)
    return rows


def method_order(results):
    known = [alg for alg, _ in METHOD_ORDER]
    names = dict(METHOD_ORDER)
    extra = sorted(alg for alg in results if alg not in names and alg not in (*RETIRED_SELECTIVE_METHODS, *RETIRED_ADAPTER_METHODS))
    return [(alg, names.get(alg, alg)) for alg in known + extra]


def mean_std(values, digits=4):
    if len(values) == 1:
        return f'{values[0]:.{digits}f}'
    return f'{mean(values):.{digits}f}±{pstdev(values):.{digits}f}'


def bytes_cell(values):
    """mean±std，两者用均值的单位，例如 40.00±10.00 GiB。"""
    units = ('B', 'KiB', 'MiB', 'GiB', 'TiB')
    avg = mean(values)
    power = 0
    while power < len(units) - 1 and avg >= 1024 ** (power + 1):
        power += 1
    scale = 1024 ** power
    if len(values) == 1:
        return f'{avg / scale:.2f} {units[power]}'
    return f'{avg / scale:.2f}±{pstdev(values) / scale:.2f} {units[power]}'


def params_cell(folds):
    counts = {(r['efficiency_at_stop']['trainable_params'], r['efficiency_at_stop']['reference_params'])
              for r in folds}
    if len(counts) == 1:
        return format_params(*counts.pop())
    trainable = mean(r['efficiency_at_stop']['trainable_params'] for r in folds)
    reference = folds[0]['efficiency_at_stop']['reference_params']
    return format_params(trainable, reference) + ' (mean)'


def build_markdown(results, progress, title, n_folds, client_names=None, class_names=None):
    results = {alg: folds for alg, folds in results.items() if alg not in (*RETIRED_SELECTIVE_METHODS, *RETIRED_ADAPTER_METHODS)}
    progress = [row for row in progress if row[0] not in (*RETIRED_SELECTIVE_METHODS, *RETIRED_ADAPTER_METHODS)]
    records = [r for folds in results.values() for r in folds.values()]
    records.extend(last for _, _, _, last, _ in progress if last is not None)
    _check_label_protocols(records)
    _check_split_protocols(records)
    _check_model_protocols(records)
    _check_training_protocols(records)
    exemplar = records[0] if records else {}
    client_names = client_names or exemplar.get('client_names') or CLIENTS
    class_names = class_names or exemplar.get('class_names') or ['OD', 'OC']
    if any(r.get('client_names', client_names) != client_names for r in records):
        raise ValueError('Inconsistent client order in result files')
    if any(r.get('class_names', class_names) != class_names for r in records):
        raise ValueError('Inconsistent segmentation classes in result files')
    policy = (exemplar.get('training_protocol') or {}).get('selection_policy', 'balanced')
    criterion = ('G/U方法按G_val、P方法按P_val选模' if policy == 'objective'
                 else '按(G_val+P_val)/2选模')
    lines = [f'# {title}', '',
             f'A_G/A_P/A_U/O：{criterion}，各行报告同一最佳轮的测试Dice（{"、".join(class_names)}）。', '']
    lines += ['## 单折结果', '',
              '| Method | Unseen | Best Round | Actual Rounds | Selection | X_val | A_G | A_P | A_U | O |',
              '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for alg, name in method_order(results):
        for fold, r in sorted(results.get(alg, {}).items()):
            stopped = f'{r["stopped_round"]}{" (early)" if r["stopped_early"] else ""}'
            lines.append(f'| {name} | {fold} {client_names[fold]} | {r["best_round"]} | {stopped} | '
                         f'{r.get("selection_metric", "(G_val+P_val)/2")} | '
                         f'{r["X_val"]:.4f} | {r["A_G"]:.4f} | {r["A_P"]:.4f} | {r["A_U"]:.4f} | '
                         f'{r["O_bar"]:.4f} |')

    lines += ['', f'## 汇总（mean ± std over completed folds）', '',
              f'仅完成全部{n_folds}折的行是正式留一均值；未完成的行标注为阶段统计。', '',
              '| Method | Params | #Folds | Best Round | Actual Rounds | Comm. (to best) | Comm. (to stop) '
              '| Memory (client max) | A_G | A_P | A_U | O |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for alg, name in method_order(results):
        folds = [r for _, r in sorted(results.get(alg, {}).items())]
        if not folds:
            lines.append(f'| {name} | - | 0/{n_folds} | - | - | - | - | - | - | - | - | - |')
            continue
        lines.append(
            f'| {name} | {params_cell(folds)} | {len(folds)}/{n_folds}'
            f'{"（阶段统计）" if len(folds) != n_folds else ""} | '
            f'{mean_std([r["best_round"] for r in folds], 1)} | '
            f'{mean_std([r["stopped_round"] for r in folds], 1)} | '
            f'{bytes_cell([r["efficiency_at_best"]["comm_bytes"] for r in folds])} | '
            f'{bytes_cell([r["efficiency_at_stop"]["comm_bytes"] for r in folds])} | '
            f'{bytes_cell([r["efficiency_at_stop"]["peak_cuda_bytes"] for r in folds])} | '
            + ' | '.join(mean_std([r[k] for r in folds]) for k in ('A_G', 'A_P', 'A_U', 'O_bar')) + ' |')

    if any((r.get('efficiency_at_stop') or r.get('efficiency') or {}).get('selective_activity')
           for r in records):
        lines += ['', 'Selective的Params表示单轮可更新坐标；实现保留稠密前向和反向计算。'
                  '完整梯度候选、优化器状态规模和累计更新并集另记于结果JSON的selective_activity。', '']
    if any((r.get('efficiency_at_stop') or r.get('efficiency') or {}).get('selection_recorded') for r in records):
        lines += ['', 'GPS的Comm.包含一次性选参梯度上传和固定掩码下发；'
                  '选参图像数、步数、耗时和显存单独记录，选参不计作全局训练轮次。', '']
    selection_runs = [(alg, fold, r['efficiency_at_stop'])
                      for alg, folds in results.items() for fold, r in folds.items()
                      if r['efficiency_at_stop'].get('selection_recorded')]
    if selection_runs:
        lines += ['', '## 一次性选参开销', '',
                  '| Method | Unseen | Source images | Backward steps | Seconds | Selection upload | Mask download | Client peak |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for alg, fold, eff in sorted(selection_runs):
            statistics = eff['selection_statistics']
            peak = max((s['peak_cuda_bytes'] for s in eff['selection_client_costs'].values()), default=0)
            lines.append(f'| {dict(METHOD_ORDER).get(alg, alg)} | {fold} {client_names[fold]} | '
                         f'{statistics["total_images"]} | {statistics["total_steps"]} | '
                         f'{statistics["seconds"]:.1f} | {bytes_cell([eff["selection_upload_bytes"]])} | '
                         f'{bytes_cell([eff["selection_download_bytes"]])} | {bytes_cell([peak])} |')

    branch_runs = [(alg, fold, r['efficiency_at_stop'])
                   for alg, folds in results.items() for fold, r in folds.items()
                   if 'parameter_breakdown' in r['efficiency_at_stop']]
    if branch_runs:
        lines += ['', '### Ditto客户端双分支成本', '',
                  '| 方法 | 折 | 共享参数 | 私有参数/客户端 | 总训练参数/客户端 | 上传/私有更新步数 | 上传/私有耗时(s) |',
                  '|---|---:|---:|---:|---:|---|---|']
        for alg, fold, eff in sorted(branch_runs):
            p = eff['parameter_breakdown']
            branch = eff['branch_training'].values()
            steps = [sum(row['steps'][b] for row in branch) for b in ('upload', 'personal')]
            seconds = [sum(row['seconds'][b] for row in branch) for b in ('upload', 'personal')]
            lines.append(f'| {alg} | {fold} | {p["shared_global_parameters"]} | '
                         f'{p["private_parameters_per_client"]} | {p["client_total_trainable_parameters"]} | '
                         f'{steps[0]}/{steps[1]} | {seconds[0]:.1f}/{seconds[1]:.1f} |')
        lines += ['', '双分支各遍历本地训练集一次；仅共享分支通信，推理使用一套参数。', '']

    if progress:
        lines += ['', '## 训练中', '',
                  '| Method | Unseen | Completed Rounds | Last Eval | Last X_val | Best Round | Best X_val '
                  '| A_G@best | A_P@best | A_U@best |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        names = dict(METHOD_ORDER)
        for alg, fold, completed, last, best in progress:
            name = names.get(alg, alg)
            if last is None:
                lines.append(f'| {name} | {fold} {client_names[fold]} | {completed} | - | - | - | - | - | - | - |')
                continue
            lines.append(f'| {name} | {fold} {client_names[fold]} | {completed} | {last["round"]} | '
                         f'{last["X_val"]:.4f} | {best["round"]} | {best["X_val"]:.4f} | '
                         f'{best["A_G"]:.4f} | {best["A_P"]:.4f} | {best["A_U"]:.4f} |')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Summarize SAM leave-one-out results')
    ap.add_argument('--save_dir', default=DEFAULT_RESULT_DIR)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--md_out', help='Markdown path (default: SAVE_DIR/results.md)')
    ap.add_argument('--title', default='Nuclei SAM benchmark')
    ap.add_argument('--dataset', choices=('nuclei',), default='nuclei')
    ap.add_argument('--group_by_protocol', action='store_true',
                    help='Write separate tables for explicitly different optimizer/loss profiles')
    ap.add_argument('--print', dest='print_only', action='store_true', help='只打印，不写文件')
    args = ap.parse_args()

    from datautil.sam.sam_tasks import task_spec
    spec = task_spec(args.dataset)
    groups = protocol_method_groups(args.save_dir, args.seed) if args.group_by_protocol else {None: None}
    tables = []
    for profile, methods in groups.items():
        results = collect(args.save_dir, args.seed, methods)
        progress = collect_progress(args.save_dir, args.seed, results, methods)
        title = f'{args.title} (seed {args.seed})' + (f' — {profile}' if profile else '')
        tables.append(build_markdown(results, progress, title, len(spec['clients']),
                                     spec['clients'], spec['classes']))
    md = '\n'.join(tables)
    if args.print_only:
        print(md)
        return
    md_out = args.md_out or os.path.join(args.save_dir, 'results.md')
    os.makedirs(os.path.dirname(os.path.abspath(md_out)), exist_ok=True)
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f'Wrote {md_out}')


def protocol_method_groups(save_dir, seed):
    """Keep explicit new profiles separate without relaxing within-table checks.

    A method directory cannot silently mix profiles across rounds or folds.
    Existing collect/build_markdown callers continue to reject mixed profiles.
    """
    by_method = {}
    for suffix in ('_result.json', '_evals.jsonl'):
        for alg, _, path in _runs(save_dir, seed, suffix):
            with open(path) as stream:
                records = [json.load(stream)] if suffix == '_result.json' else [json.loads(s) for s in stream if s.strip()]
            for record in records:
                profile = (record.get('training_protocol') or {}).get('recipe', 'legacy')
                if alg in by_method and by_method[alg] != profile:
                    raise ValueError(f'Method {alg} mixes training protocols; use separate directories')
                by_method[alg] = profile
    groups = {}
    for method, profile in sorted(by_method.items()):
        groups.setdefault(profile, set()).add(method)
    return groups or {None: None}


if __name__ == '__main__':
    main()
