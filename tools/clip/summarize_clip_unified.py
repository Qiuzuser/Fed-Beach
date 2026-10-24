#!/usr/bin/env python3
"""Summarize completed, source-validation-selected six-fold CLIP results."""
import argparse
import json
from pathlib import Path
from statistics import mean,pstdev
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from util.clip.protocol import ROOT,VERSION,METHOD_NAMES,BACKBONES,METHODS


def cell(values,digits=4):
    return f'{mean(values):.{digits}f}' if len(values)==1 else f'{mean(values):.{digits}f}±{pstdev(values):.{digits}f}'


def summarize(root,seed=0):
    groups={}
    for path in Path(root).glob(f'*/*/unseen*_seed{seed}/result.json'):
        record=json.loads(path.read_text())
        if record.get('version')!=VERSION or not record.get('test_evaluated') or record.get('smoke_samples'):
            continue
        groups.setdefault((record['backbone'],record['alg']),[]).append(record)
    lines=['# CLIP统一双骨干实验','',
        'G/U方法以G_val选模，P方法以P_val选模；每行G/P/U/O来自同一选定checkpoint。',
        '只汇总完整数据的已完成折；不足6折时仅为阶段性统计，6/6才是最终六折均值。',
        '标准差为当前已完成留出域之间的总体标准差。','',
        '| 骨干 | 方法 | 完成折 | G | P | U | O | 最佳轮 | 停止轮 | Params | Comm至最佳(GiB) | 峰值显存(GiB) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for backbone in BACKBONES:
        for method in METHODS:
            records=groups.get((backbone,method),[])
            if not records:
                lines.append(f'| {backbone} | {METHOD_NAMES[method]} | 0/6 | — | — | — | — | — | — | — | — | — |');continue
            keys=set()
            for r in records:
                policy=json.loads(json.dumps(r['training_protocol']))
                # Learning rate is allowed to differ only as a validation-selected trial.
                policy['optimizer'].pop('base_lr',None)
                keys.add((r['data']['assignments_sha256'],json.dumps(r['model'],sort_keys=True),
                          json.dumps(policy,sort_keys=True),r['implementation']['sha256'],
                          r['reference_lr'],
                          json.dumps(r.get('search',{}).get('multipliers'),sort_keys=True)))
            if len(keys)!=1:raise ValueError('Cannot mix datasets, models, implementations, recipes or LR search ranges within a summary row')
            if len({r['unseen'] for r in records})!=len(records):raise ValueError('Duplicate leave-one-client-out folds')
            lines.append(f'| {backbone} | {METHOD_NAMES[method]} | {len(records)}/6 | '+
                ' | '.join(cell([r[k] for r in records]) for k in ('G','P','U','O'))+' | '+
                cell([r['best_round'] for r in records],1)+' | '+cell([r['stopped_round'] for r in records],1)+' | '+
                (records[0]['efficiency_at_best']['params'] if
                 len({r['efficiency_at_best']['trainable_parameters'] for r in records})==1 else
                 cell([r['efficiency_at_best']['trainable_parameters']/1e6 for r in records],2)+'M('+
                 cell([100*r['efficiency_at_best']['trainable_parameters']/r['efficiency_at_best']['reference_parameters']
                       for r in records],2)+'%)')+' | '+
                cell([r['efficiency_at_best']['communication_bytes']/2**30 for r in records],2)+' | '+
                cell([r['efficiency_at_stop']['peak_cuda_bytes']/2**30 for r in records],2)+' |')
    lines+=['','调参成本另计：各result.json中的search记录三档学习率的累计训练轮数、通信、耗时和最大显存；主表展示选中训练轨迹的成本。','']
    lines+=['Selective的Params为最佳轮的客户端实际活动量；不同折选参量不同时展示均值±标准差。',
            '逐客户端活动量、累计触及量和探测／选择／教师成本见各结果的parameter_activity；额外阶段已计入总成本。',
            '各方法的最佳轮对应各自验证峰值，不表示达到同一性能目标的收敛速度。','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'result/CLIP')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--print',dest='print_only',action='store_true');args=p.parse_args()
    text=summarize(args.root,args.seed)
    if args.print_only:print(text)
    else:
        args.root.mkdir(parents=True,exist_ok=True);(args.root/'results.md').write_text(text)
        print(args.root/'results.md')


if __name__=='__main__':main()
