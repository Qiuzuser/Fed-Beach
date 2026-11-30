"""Open Recall / Closed Acc, QA-weighted All, client macro and raw predictions."""
import json
from pathlib import Path
from util.vlm.answer_metrics import (
    normalize_answer, score_answer, ANSWER_METRIC_PROTOCOL, METRIC_NAMES,
)
from datautil.vlm.vlm_unified import loader


def evaluate(model,rows,args,client,path,round_idx,checkpoint,capability):
    counts={k:{'score_sum':0.,'count':0} for k in ('All','Open','Closed')}
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        for batch in loader(rows,args,client):
            for row in batch:
                output=model.generate_one(row)
                kind={'OPEN':'Open','CLOSED':'Closed'}.get(str(row['answer_type']).upper())
                if kind is None:raise ValueError(f'Unknown question type: {row["id"]}')
                score=score_answer(output['raw_output'],str(row['answer']),row['answer_type'])
                # Summing per-QA scores equals weighting the two type means by N.
                for key in ('All',kind):counts[key]['count']+=1;counts[key]['score_sum']+=score
                record={k:row.get(k) for k in ('id','image','dataset','answer_type','question_type','language','question')}
                record.update(output,client=client,backbone=args.backbone,method=args.alg,seed=args.seed,fold=args.unseen,
                    round=round_idx,checkpoint=checkpoint,capability=capability,reference_answer=row['answer'],
                    normalized_prediction=normalize_answer(output['raw_output']),
                    normalized_reference=normalize_answer(str(row['answer'])),
                    answer_score=score,answer_metric=METRIC_NAMES[kind],metric_protocol=ANSWER_METRIC_PROTOCOL)
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)
    return {key:{**value,'metric':METRIC_NAMES[key],
                 'accuracy':value['score_sum']/value['count'] if value['count'] else None}
            for key,value in counts.items()}


def macro(values):
    result={}
    for key in ('All','Open','Closed'):
        present=[v[key]['accuracy'] for v in values if v[key]['count']]
        result[key]={'metric':METRIC_NAMES[key], 'accuracy':sum(present)/len(present) if present else None,
            'count':sum(v[key]['count'] for v in values),'clients_with_samples':len(present)}
    return result


def evaluate_visible(method,sources,args,split,round_idx,checkpoint,root):
    global_model=method.global_model(count_communication=True)
    global_scores={c:evaluate(global_model,s[split],args,c,Path(root)/f'G_client{c}.jsonl',
                    round_idx,checkpoint,'G') for c,s in sources.items()}
    personal_scores={c:evaluate(method.personal_model(c),s[split],args,c,Path(root)/f'P_client{c}.jsonl',
                    round_idx,checkpoint,'P') for c,s in sources.items()}
    method.observe_memory()
    return {'G':macro(list(global_scores.values())),'P':macro(list(personal_scores.values())),
            'clients':{'G':global_scores,'P':personal_scores}}
