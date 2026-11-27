#!/usr/bin/env python3
"""Compare the three MedSAM FedAvg-Adapter trials, selecting by G_val only."""
import argparse
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path


def read_jsonl(path):
    records = []
    if path.is_file():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A writer may still be appending the last evaluation record.
                continue
    return records


def summarize(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    tasks = manifest['tasks']
    expected = manifest['learning_rates']
    if (len(tasks) != len(expected) or len(set(expected)) != len(expected)
            or [t['learning_rate'] for t in tasks] != expected
            or {t['fold'] for t in tasks} != {manifest['held_out_fold']}
            or {t['seed'] for t in tasks} != {manifest['seed']}
            or {t['backbone'] for t in tasks} != {'medsam'}):
        raise ValueError('Expected one matched MedSAM fold, seed and ordered LR candidates')
    queue_path = Path(manifest['queue_run_dir']) / 'queue_status.json'
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else {'tasks': []}
    queue_rows = {r['task_id']: r for r in queue['tasks']}
    trials = []
    for task in tasks:
        path = Path(task['result'])
        record = json.loads(path.read_text()) if path.exists() else None
        evals = read_jsonl(Path(task['prefix'] + '_evals.jsonl'))
        if any(not math.isfinite(r['G_val']) for r in evals):
            raise ValueError('Nonfinite visible validation score')
        # max returns the first tied maximum: preserve the earlier checkpoint.
        best = max(evals, key=lambda r: r['G_val']) if evals else None
        state = queue_rows.get(task['task_id'], {})
        row = dict(model='MedSAM', method='fedavgadapter_sam', task_id=task['task_id'],
                   learning_rate=task['learning_rate'], fold=task['fold'],
                   status=state.get('status', 'not_submitted'), gpu=state.get('gpu'),
                   latest_round=evals[-1]['round'] if evals else 0)
        if record is not None:
            if (record['alg'] != 'fedavgadapter_sam' or record['seed'] != task['seed']
                    or record['unseen_client'] != task['fold']
                    or record['model'] != task['expected_model']
                    or record['training_protocol'] != task['expected_training_protocol']
                    or record['selection_metric'] != 'G_val'
                    or not 50 <= record['stopped_round'] <= 200):
                raise ValueError('Mismatched Adapter LR-search result: ' + str(path))
            if best is None or (best['round'], best['G_val']) != (record['best_round'], record['G_val']):
                raise ValueError('Result differs from the earliest visible G_val maximum: ' + str(path))
            row.update(status='completed', best_round=record['best_round'], stopped_round=record['stopped_round'])
            values = record
        elif best:
            row['best_round'] = best['round']
            values = best
        else:
            values = None
        if values:
            for source, dest in [('G_val', 'G_val'), ('A_G', 'G'), ('A_P', 'P'), ('A_U', 'U'), ('O_bar', 'O')]:
                if not math.isfinite(values[source]):
                    raise ValueError('Nonfinite reported metric')
                row[dest] = values[source]
        trials.append(row)
    complete = all(r['status'] == 'completed' for r in trials)
    terminal = all(r['status'] in ('completed', 'failed', 'cancelled') for r in trials)
    selected = None
    if complete:
        winner = max(trials, key=lambda r: r['G_val'])
        selected = {k: winner[k] for k in ['task_id', 'learning_rate', 'G_val', 'best_round', 'G', 'P', 'U', 'O']}
    report = dict(updated_at=datetime.now().astimezone().isoformat(), method='fedavgadapter_sam',
                  backbone='medsam', held_out_fold=manifest['held_out_fold'],
                  held_out_domain=manifest['held_out_domain'], seed=manifest['seed'],
                  criterion='visible G_val only; no test/U selection; ties retain earlier configured candidate',
                  selection_complete=complete, all_trials_finished=terminal,
                  search_status='completed' if complete else 'finished_with_failures' if terminal else 'in_progress',
                  selected=selected, trials=trials,
                  metric_unit='JSON/CSV fractions; Markdown Dice percent')
    lines = ['# MedSAM FedAvg–Adapter 学习率探索', '',
             f"留出域：{manifest['held_out_domain']}（fold={manifest['held_out_fold']}），seed={manifest['seed']}。",
             '', '仅初始学习率改变，均余弦衰减至1e-6。三档全部完成后按可见G_val选取学习率；G/P/U/O仅用于测试报告，不用于选型。运行中的指标为阶段性最佳验证轮对应的测试值。', '',
             '| 初始学习率 | 状态 | GPU | 最新验证轮 | 最佳轮 | 停止轮 | G_val | G | P | U | O |',
             '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in trials:
        values = [f"{row['learning_rate']:g}", row['status'], row['gpu'] if row['gpu'] is not None else '—',
                  row['latest_round'], row.get('best_round', '—'), row.get('stopped_round', '—')]
        values += [f'{100*row[k]:.2f}' if k in row else '—' for k in ['G_val', 'G', 'P', 'U', 'O']]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    if selected:
        lines += ['', f"可见验证集选出的初始学习率：**{selected['learning_rate']:g}**；G_val={100*selected['G_val']:.2f}%。",
                  '', '这是单骨干、单留出折的探索结果，不是七折最终成绩，也不自动修改其他方法或正式实验学习率。']
    elif terminal:
        lines += ['', '存在失败或取消的候选，未形成完整三档比较；不据部分结果确定建议学习率。']
    stream = io.StringIO()
    columns = ['model', 'method', 'task_id', 'learning_rate', 'fold', 'status', 'gpu', 'latest_round',
               'best_round', 'stopped_round', 'G_val', 'G', 'P', 'U', 'O']
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(trials)
    output = Path(manifest['result_root'])
    output.mkdir(parents=True, exist_ok=True)
    for name, text in [('comparison.json', json.dumps(report, ensure_ascii=False, indent=2)+'\n'),
                       ('comparison.md', '\n'.join(lines)+'\n'), ('comparison.csv', '\ufeff'+stream.getvalue())]:
        path = output / name
        temporary = path.with_name(path.name+'.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    print(json.dumps(summarize(parser.parse_args().manifest), ensure_ascii=False))
