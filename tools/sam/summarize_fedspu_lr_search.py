#!/usr/bin/env python3
"""Summarize one shared-fold FedSPU LR search; choose only by visible P_val."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    queue_path = Path(manifest['queue_run_dir']) / 'queue_status.json'
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else {'tasks': []}
    status = {t['task_id']: t['status'] for t in queue['tasks']}
    rows = []
    selected = {}
    expected_rates = set(manifest.get('learning_rates', [t['learning_rate'] for t in manifest['tasks']]))
    cancelled = set(manifest.get('cancelled_task_ids', []))
    for task in manifest['tasks']:
        result_path = Path(task['result'])
        record = json.loads(result_path.read_text()) if result_path.exists() else None
        evals = read_jsonl(Path(task['prefix'] + '_evals.jsonl'))
        best = max(evals, key=lambda r: r['P_val']) if evals else None
        row = {'model': 'SAM-B' if task['backbone'] == 'sam' else 'MedSAM',
               'task_id': task['task_id'], 'learning_rate': task['learning_rate'],
               'fold': task['fold'], 'status': ('cancelled' if task['task_id'] in cancelled
                                               else status.get(task['task_id'], 'not_submitted')),
               'latest_round': evals[-1]['round'] if evals else 0}
        if record is not None:
            if (record['alg'] != 'fedspu_sam' or record['unseen_client'] != task['fold']
                    or record['seed'] != task['seed'] or record['model'] != task['expected_model']
                    or record['training_protocol'] != task['expected_training_protocol']
                    or record['selection_metric'] != 'P_val' or not 50 <= record['stopped_round'] <= 200):
                raise ValueError('Mismatched FedSPU search result: ' + str(result_path))
            if best is None or best['round'] != record['best_round'] or best['P_val'] != record['P_val']:
                raise ValueError('Result does not match earliest validation maximum: ' + str(result_path))
            row.update(status='completed', best_round=record['best_round'], stopped_round=record['stopped_round'],
                       P_val=record['P_val'], G=record['A_G'], P=record['A_P'], U=record['A_U'], O=record['O_bar'])
        elif best:
            row.update(best_round=best['round'], P_val=best['P_val'], G=best['A_G'], P=best['A_P'], U=best['A_U'], O=best['O_bar'])
        rows.append(row)
    for model in ('SAM-B', 'MedSAM'):
        candidates = [r for r in rows if r['model'] == model]
        if (len(candidates) == len(expected_rates)
                and {r['learning_rate'] for r in candidates} == expected_rates
                and all(r['status'] == 'completed' for r in candidates)):
            if any(not math.isfinite(r['P_val']) for r in candidates):
                raise ValueError('Nonfinite selection metric')
            winner = max(candidates, key=lambda r: r['P_val'])
            selected[model] = {'learning_rate': winner['learning_rate'], 'P_val': winner['P_val'],
                               'best_round': winner['best_round'], 'task_id': winner['task_id']}
    report = {'updated_at': datetime.now().astimezone().isoformat(), 'held_out_fold': manifest['held_out_fold'],
              'held_out_domain': manifest['held_out_domain'], 'criterion': 'visible P_val only',
              'search_status': manifest.get('status', 'active'),
              'selection_complete': len(selected) == 2, 'selected': selected, 'trials': rows}
    lines = [f"FedSPU学习率探索：留出{manifest['held_out_domain']}，seed={manifest['seed']}。",
             '', f'按可见P_val选学习率；一个骨干全部{len(expected_rates)}档结束后才确定胜出项。运行中的数值是阶段性最佳验证轮结果。', '',
             '| 模型 | 初始学习率 | 状态 | 最新轮 | 最佳轮 | 停止轮 | P_val | G | P | U | O |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    if cancelled:
        lines[2] = '学习率探索已按用户要求停止；已完成成绩和完整断点保留，未完成项标为cancelled。未完成全部候选，不给出最终学习率选型。'
    for row in rows:
        values = [row['model'], f"{row['learning_rate']:g}", row['status'], row['latest_round'],
                  row.get('best_round', '-'), row.get('stopped_round', '-')]
        values.extend(f'{100*row[key]:.2f}' if key in row else '-' for key in ('P_val', 'G', 'P', 'U', 'O'))
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    for model, winner in selected.items():
        lines.extend(['', f"{model}按P_val选出的学习率：{winner['learning_rate']:g}，P_val={100*winner['P_val']:.2f}%。"])
    output = Path(manifest['result_root'])
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('comparison.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n'),
                       ('comparison.md', '\n'.join(lines) + '\n')]:
        temp = output / (name + '.tmp')
        temp.write_text(data)
        temp.replace(output / name)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.manifest), ensure_ascii=False))
