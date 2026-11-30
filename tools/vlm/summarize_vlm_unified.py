#!/usr/bin/env python3
"""Summarize only the validation-selected candidate from each outer fold."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import sys
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from util.vlm.protocol import ROOT, VERSION, json_write
from util.vlm.answer_metrics import ANSWER_METRIC_PROTOCOL
from util.vlm.adapter_protocol import VERSION as ADAPTER_VERSION
from util.vlm.selective_protocol import VERSION as SELECTIVE_VERSION, SUPPORTED_METHODS as SELECTIVE_METHODS


def fold_contract(result, selection):
    """Compare folds while allowing their validation-selected LR to differ."""
    identity=copy.deepcopy({k:result[k] for k in ('protocol','model','implementation') if k in result})
    if 'data' in result:
        identity['data_split']={k:result['data'].get(k) for k in ('protocol','manifest_sha256')}
    factor=selection['selected_lr_multiplier']
    if not math.isfinite(factor) or factor<=0:raise ValueError('Invalid selected learning-rate multiplier')
    optimizer=identity['protocol'].get('optimizer',{})
    for key in ('lr','adapter_lr','prompt_lr','projector_lr'):
        if key in optimizer and optimizer[key] is not None:
            optimizer[key]=float(f'{optimizer[key]/factor:.12g}')
    if 'ditto' in identity['protocol']:identity['protocol']['ditto'].pop('fold',None)
    return identity


def summarize(root):
    groups=defaultdict(list)
    for selection_path in sorted(root.glob('*/*/unseen*_seed*/selection.json')):
        selection=json.loads(selection_path.read_text())
        result_path=Path(selection['selected_trial'])/'result.json'
        if not result_path.exists():continue
        result=json.loads(result_path.read_text())
        if result['smoke_samples']:continue
        evaluation=result['protocol'].get('evaluation',{})
        if evaluation.get('answer_metric_protocol') != ANSWER_METRIC_PROTOCOL:
            raise ValueError(f'Unsupported VLM answer metric protocol in {result_path}; '
                             f'expected {ANSWER_METRIC_PROTOCOL}')
        version=result['protocol']['version']
        if result['protocol'].get('method')=='fedpha_vlm':
            if (result['selection_metric']!='P_val' or result['protocol']['selection_metric']!='P_val'
                    or selection['selection_policy']!='objective'):
                raise ValueError('FedPHA results must be selected using visible-client P_val')
        if result['protocol'].get('method')=='fkgcoop_vlm':
            if (result['selection_metric']!='G_val' or result['protocol']['selection_metric']!='G_val'
                    or selection['selection_policy']!='objective'):
                raise ValueError('f-KgCoOp results must be selected using visible-source G_val')
        if version == ADAPTER_VERSION:
            expected='P_val' if result['protocol']['method'] in ('ditto_vlm','blend_vlm') else 'G_val'
            if (result['selection_metric']!=expected or result['protocol']['selection_metric']!=expected
                    or selection['selection_policy']!='objective'):
                raise ValueError('Adapter result does not use the declared objective selection rule')
        if version == SELECTIVE_VERSION:
            method=result['protocol']['method']
            expected='P_val' if method=='fedspu_vlm' else 'G_val'
            if (method not in SELECTIVE_METHODS
                    or result['selection_metric']!=expected or result['protocol']['selection_metric']!=expected
                    or selection['selection_policy']!='objective'):
                raise ValueError('Selective result does not use the declared objective selection rule')
        groups[(version,result['protocol']['backbone'],result['protocol']['method'],result['seed'],result['selection_metric'])].append((result,selection))
    summaries=[]
    for (version,backbone,method,seed,metric),values in sorted(groups.items()):
        folds=[r['fold'] for r,s in values]
        if len(set(folds))!=len(folds):raise ValueError('Duplicate outer fold')
        identity=fold_contract(*values[0])
        if any(fold_contract(r,s)!=identity for r,s in values[1:]):
            raise ValueError('Outer folds use different model, data split, code or training recipes')
        complete=set(folds)==set(range(4))
        row={'protocol_version':version,'backbone':backbone,'method':method,'seed':seed,'selection_metric':metric,
             'completed_folds':len(folds),'complete_4_fold_result':complete,'folds':folds}
        evaluation=values[0][0]['protocol']['evaluation']
        row['answer_metric_protocol']=evaluation['answer_metric_protocol']
        for kind in ('All','Open','Closed'):
            row[f'{kind}_metric']=evaluation['metrics'][kind]
        # Partial results remain explicitly partial; never call them four-fold means.
        for field in ('G','P','U','O','best_round','stopped_round'):
            row[field+'_mean']=sum(r[field] for r,s in values)/len(values)
        for capability in ('G','P','U'):
            for kind in ('All','Open','Closed'):
                scores=[r['metrics'][capability][kind]['accuracy'] for r,s in values]
                row[f'{capability}_{kind}']=None if any(v is None for v in scores) else sum(scores)/len(scores)
                row[f'{capability}_{kind}_samples']=sum(r['metrics'][capability][kind]['count'] for r,s in values)
        for kind in ('All','Open','Closed'):
            scores=[r['metrics']['O'][kind]['accuracy'] for r,s in values]
            row[f'O_{kind}']=None if any(v is None for v in scores) else sum(scores)/len(scores)
        row['Params']=values[0][0]['efficiency_at_best']['params']
        row['inference_Params']=values[0][0]['efficiency_at_best'].get('inference_params',row['Params'])
        row['comm_to_best_mean_bytes']=sum(r['efficiency_at_best']['communication_bytes'] for r,s in values)/len(values)
        row['comm_actual_sum_bytes']=sum(r['efficiency_at_stop']['communication_bytes'] for r,s in values)
        row['search_total_bytes']=sum(s['search_communication_bytes']+r['efficiency_at_stop']['final_evaluation_bytes'] for r,s in values)
        row['search_total_rounds']=sum(s['search_rounds'] for r,s in values)
        row['search_additional_validation_QA']=sum(s.get('search_additional_validation_QA',0) for r,s in values)
        row['search_additional_validation_seconds']=sum(s.get('search_additional_validation_seconds',0.) for r,s in values)
        row['gpu_peak_bytes']=max(r['efficiency_at_stop']['peak_cuda_bytes'] for r,s in values)
        row['per_fold']=[{'fold':r['fold'],'best_round':r['best_round'],'stopped_round':r['stopped_round'],
                          'lr_multiplier':s['selected_lr_multiplier']} for r,s in values]
        if version in ('vlm_mistral_selective_fp32_v2', SELECTIVE_VERSION):
            # Dynamic masks/layers touch different totals across folds. Keep
            # these separate from the fixed per-round update budget in Params.
            def touched(eff):
                activity=eff['activity']
                return activity.get('cumulative_global_parameters',
                    activity.get('cumulative_global_LLM_union',0)+activity.get('selector',{}).get('projector_parameters',0))
            row['active_parameters_mean']=sum(r['efficiency_at_best']['trainable_parameters'] for r,s in values)/len(values)
            row['cumulative_touched_best_mean']=sum(touched(r['efficiency_at_best']) for r,s in values)/len(values)
            row['cumulative_touched_stop_mean']=sum(touched(r['efficiency_at_stop']) for r,s in values)/len(values)
            row['probe_train_QA_to_stop']=sum(p['QA'] for r,s in values for p in r['efficiency_at_stop']['activity'].get('probe_costs',{}).values())
            row['probe_seconds_to_stop']=sum(p['seconds'] for r,s in values for p in r['efficiency_at_stop']['activity'].get('probe_costs',{}).values())
            row['search_client_seconds']=sum(s.get('search_client_seconds',0.) for r,s in values)
            row['teacher_forward_QA']=0
            inference=sum(r['efficiency_at_best']['inference_trainable_parameters'] for r,s in values)/len(values)
            reference=values[0][0]['efficiency_at_best']['reference_parameters']
            row['inference_Params']=f'{inference/1e6:.1f}M({100*inference/reference:.2f}%)'
            for fold,(result,selection) in zip(row['per_fold'],values):
                fold['activity_at_best']=result['efficiency_at_best']['activity']
                fold['activity_at_stop']=result['efficiency_at_stop']['activity']
        summaries.append(row)
    return summaries


def write_summary(root,rows):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    json_write(root/'summary.json',rows)
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row if k not in ('per_fold','folds')))
        with (root/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    lines=['# VLM 实验结果','', 'G/P/U/O 为 0–1，按折宏平均；不足四折标为 partial。Rounds 是各方法自身最佳验证轮，不表示同一性能目标的收敛速度。',
        '', 'Comm. best 为到最佳轮的每折平均；Comm. stop 为所报折到实际停止的总量；Search 包含所有学习率候选与选中模型最终评估。',
        'Params 按客户端逻辑可训练参数计数（Ditto 含两分支）；Inference Params 为单次推理使用的可训练参数。GPU 为实测峰值。','',
        '| Protocol | Backbone | Method | X | Folds | G | P | U | O | Best/Stop (mean) | Params | Inference Params | Comm. best GiB | Comm. stop GiB | Search GiB | GPU peak GiB |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f'| {r["protocol_version"]} | {r["backbone"]} | {r["method"]} | {r["selection_metric"]} | {r["completed_folds"]}/4'+('' if r['complete_4_fold_result'] else ' partial')+
            ' | '+' | '.join(f'{r[k+"_mean"]:.4f}' for k in ('G','P','U','O'))+
            f' | {r["best_round_mean"]:.1f}/{r["stopped_round_mean"]:.1f} | {r["Params"]} | {r["inference_Params"]}'+
            f' | {r["comm_to_best_mean_bytes"]/2**30:.3f} | {r["comm_actual_sum_bytes"]/2**30:.3f}'+
            f' | {r["search_total_bytes"]/2**30:.3f} | {r["gpu_peak_bytes"]/2**30:.2f} |')
    lines+=['','## VQA 得分：数量加权 All / Open Recall / Closed Acc','',
        'N 为各折评估样本次数之和；跨折重复评价不去重。O 是能力平均，没有独立样本数；缺少题型时记为 —。','',
        '| Protocol | Backbone | Method | Capability | All Score | Open Recall | Closed Acc | N All | N Open | N Closed |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        for capability in ('G','P','U','O'):
            scores=[r[f'{capability}_{kind}'] for kind in ('All','Open','Closed')]
            counts=[r.get(f'{capability}_{kind}_samples','—') for kind in ('All','Open','Closed')]
            lines.append(f'| {r["protocol_version"]} | {r["backbone"]} | {r["method"]} | {capability} | '+
                ' | '.join('—' if score is None else f'{score:.4f}' for score in scores)+' | '+
                ' | '.join(str(n) for n in counts)+' |')
    selective=[r for r in rows if 'active_parameters_mean' in r]
    if selective:
        lines+=['','## Selective 更新预算与选择成本','',
            'Active和Touched按折平均；Probe统计所选学习率训练到停止轮的额外梯度探测；探测时间已计入Search client time。三者无额外教师。完整逐轮/逐张量诊断在result.json和rounds.jsonl。','',
            '| Backbone | Method | Active M/round | Touched M best/stop | Probe QA | Probe seconds | Search client seconds |',
            '|---|---|---|---|---|---|---|']
        for r in selective:
            lines.append(f'| {r["backbone"]} | {r["method"]} | {r["active_parameters_mean"]/1e6:.3f} | '+
                f'{r["cumulative_touched_best_mean"]/1e6:.3f}/{r["cumulative_touched_stop_mean"]/1e6:.3f} | '+
                f'{r["probe_train_QA_to_stop"]} | {r["probe_seconds_to_stop"]:.2f} | {r["search_client_seconds"]:.2f} |')
    (root/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'result/VLM'/VERSION)
    args=p.parse_args();rows=summarize(args.root);write_summary(args.root,rows)
    print(f'{len(rows)} method/backbone/seed groups summarized under {args.root}')


if __name__=='__main__':main()
