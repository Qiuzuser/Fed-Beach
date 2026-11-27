#!/usr/bin/env python3
"""Summarize completed, source-validation-selected six-fold CLIP results."""
import argparse
import json
from pathlib import Path
from statistics import mean,pstdev
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from util.clip.protocol import ROOT,VERSION,GDR_VERSION,METHOD_NAMES,BACKBONES,METHODS,EVALUATION_METRICS


def cell(values,digits=4):
    return f'{mean(values):.{digits}f}' if len(values)==1 else f'{mean(values):.{digits}f}±{pstdev(values):.{digits}f}'


def summarize(root,seed=0,model_dirs=None,eval_metric='bacc'):
    if eval_metric not in EVALUATION_METRICS:raise ValueError('Unknown CLIP evaluation metric')
    groups={}
    for path in Path(root).glob(f'*/*/unseen*_seed{seed}/result.json'):
        if model_dirs is not None and path.relative_to(root).parts[0] not in model_dirs:continue
        record=json.loads(path.read_text())
        if record.get('evaluation_metric','bacc')!=eval_metric:continue
        if record.get('version') not in (VERSION,GDR_VERSION) or not record.get('test_evaluated') or record.get('smoke_samples'):
            continue
        groups.setdefault((record['backbone'],record['alg']),[]).append(record)
    lines=['# CLIP统一双骨干实验','',
        f'主评测指标：{eval_metric.upper()}；验证选模及G/P/U/O采用相同指标，各可见客户端等权平均。',
        'G/U方法以G_val选模，P方法以P_val选模；每行G/P/U/O来自同一选定checkpoint。',
        '只汇总完整数据的已完成折；不足6折时仅为阶段性统计，6/6才是最终六折均值。',
        '标准差为当前已完成留出域之间的总体标准差。','',
        '| 骨干 | 方法 | 完成折 | G | P | U | O | 最佳轮 | 停止轮 | Params | Comm至最佳(GiB) | 峰值显存(GiB) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    if eval_metric == 'auc':
        lines.insert(3, 'AUC采用宏平均OvR：对每个完整客户端评估集计算各类别ROC AUC后等权平均，使用模型预测概率；无正例或无负例的类别显式记录并排除，全部不可定义时报错。')
    for backbone in BACKBONES:
        for method in ('zeroshot',*METHODS):
            records=groups.get((backbone,method),[])
            name='Zero-shot (0 training)' if method=='zeroshot' else METHOD_NAMES[method]
            if not records:
                lines.append(f'| {backbone} | {name} | 0/6 | — | — | — | — | — | — | — | — | — |');continue
            if len({r['unseen'] for r in records})!=len(records):raise ValueError('Duplicate leave-one-client-out folds')
            if method=='zeroshot':
                keys={(r['pretrained']['data']['assignments_sha256'],
                       json.dumps(r['pretrained']['model'],sort_keys=True),
                       r['pretrained']['source_sha256'], r['pretrained']['implementation']['sha256'],
                       r['pretrained']['text_template'], r['seed']) for r in records}
                if len(keys)!=1:raise ValueError('Cannot mix zero-shot datasets, models, implementations or templates')
                lines.append(f'| {backbone} | {name} | {len(records)}/6 | '+
                             ' | '.join(cell([r[k] for r in records]) for k in ('G','P','U','O'))+
                             ' | 0 | 0 | 0 (0.00%) | 0.00 | — |')
                continue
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
    lines+=['','当前默认配方：全参FedAvg基础lr=0.00001；LoRA及默认Adapter三方法基础lr=0.001；默认Prompt三方法基础lr=0.0006；均采用weight_decay=0.1、无warmup、累计步数余弦衰减。LoRA最低学习率为1e-6，其余上述方法为0；历史实验和学习率探索的实际配置以各结果的training_protocol为准。显式调参成本另计：result.json中的search记录各档的累计训练轮数、通信、耗时和最大显存；主表展示选中训练轨迹的成本。','']
    lines+=['Selective的Params为最佳轮的客户端实际活动量；不同折选参量不同时展示均值±标准差。',
            'SPIDER的Params和通信按全部视觉Block候选计数；每步回退掩码的非零数量单列，不视为稀疏训练开销。',
            '逐客户端活动量、累计触及量和探测／选择／教师成本见各结果的parameter_activity；额外阶段已计入总成本。',
            '各方法的最佳轮对应各自验证峰值，不表示达到同一性能目标的收敛速度。','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'result/CLIP')
    p.add_argument('--model_dirs',nargs='+',help='Only include these model folder names under root')
    p.add_argument('--output',type=Path,help='Summary destination; defaults to root/results.md')
    p.add_argument('--eval_metric',choices=EVALUATION_METRICS,default='bacc')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--print',dest='print_only',action='store_true');args=p.parse_args()
    text=summarize(args.root,args.seed,args.model_dirs,args.eval_metric)
    if args.print_only:print(text)
    else:
        output=args.output or args.root/'results.md'
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(text)
        print(output)


if __name__=='__main__':main()
