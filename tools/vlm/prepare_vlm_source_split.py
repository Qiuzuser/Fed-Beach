#!/usr/bin/env python3
"""Preserve image splits; exclude approved invalid QA and source/U overlap."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from datautil.vlm.vlm_split import PROTOCOL, EXCLUDED_EMPTY_REFERENCE_ID

ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'VLM'
DATASETS = ('SLAKE-EN', 'VQA-RAD', 'VQA-Med-2019', 'PathVQA')
SPLITS = ('train', 'validation', 'test')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def identities(rows):
    result = {key: set() for key in ('image', 'group_id', 'image_sha256',
                                    'pixel_sha256', 'case_id', 'medpix_image_id')}
    for row in rows:
        for key in ('image', 'group_id', 'image_sha256', 'pixel_sha256'):
            result[key].add(row[key])
        result['case_id'].update(row['case_ids'])
        stem = Path(row['image']).stem.lower()
        if row['dataset'] in ('VQA-RAD', 'VQA-Med-2019') and re.fullmatch(r'synpic\d+', stem):
            result['medpix_image_id'].add(stem)
    return result


def overlap(left, right):
    a, b = identities(left), identities(right)
    return {key: len(a[key] & b[key]) for key in a}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True, help='Temporary base split generated from approved sources')
    parser.add_argument('--exclude-yes-no-conflicts', action='store_true', default=True,
                        help='Quarantine both answers in same-image/question yes/no conflicts.')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    parent = args.parent.resolve()
    manifest = json.loads((parent / 'manifest.json').read_text())
    if manifest['protocol'] != 'vlm_image_case_groups_70_10_20_v1':
        raise ValueError('Unexpected source split protocol')
    for item in manifest['source_files']:
        if sha(ROOT / item['path']) != item['sha256']:
            raise ValueError(f'Source changed: {item["path"]}')
    data = {ds: {s: json.loads((parent / ds / f'{s}.json').read_text())
                 for s in SPLITS} for ds in DATASETS}
    all_rows = [r for splits in data.values() for rows in splits.values() for r in rows]
    if len(all_rows) != manifest['qa_records_total'] or len({r['id'] for r in all_rows}) != len(all_rows):
        raise ValueError('Source record count or record IDs changed')
    original_rows = all_rows
    grouped = defaultdict(list)
    for row in original_rows:
        key = (row['dataset'], row['pixel_sha256'], ' '.join(row['question'].lower().split()))
        grouped[key].append(row)
    binary_conflicts, quarantined_ids = [], set()
    if args.exclude_yes_no_conflicts:
        for (ds, pixel_hash, question), rows in sorted(grouped.items()):
            answers = {' '.join(r['answer'].lower().split()) for r in rows}
            if not {'yes', 'no'} <= answers:
                continue
            quarantined_ids.update(r['id'] for r in rows)
            binary_conflicts.append({
                'dataset': ds, 'pixel_sha256': pixel_hash,
                'question_normalized': question, 'answers_normalized': sorted(answers),
                'action': 'Quarantine the complete conflicting QA group; no answer is chosen or rewritten.',
                'records': rows,
            })
        data = {ds: {s: [r for r in rows if r['id'] not in quarantined_ids]
                     for s, rows in splits.items()} for ds, splits in data.items()}
        all_rows = [r for splits in data.values() for rows in splits.values() for r in rows]
        if len(all_rows) + len(quarantined_ids) != len(original_rows):
            raise ValueError('Non-exhaustive conflict quarantine')
    empty_rows = [r for r in original_rows if not r['answer'].strip()]
    if len(empty_rows) != 1 or empty_rows[0]['id'] != EXCLUDED_EMPTY_REFERENCE_ID:
        raise ValueError('Empty-reference annotations differ from the approved single-QA exclusion')
    data = {ds: {s: [r for r in rows if r['id'] != EXCLUDED_EMPTY_REFERENCE_ID]
                 for s, rows in splits.items()} for ds, splits in data.items()}
    all_rows = [r for splits in data.values() for rows in splits.values() for r in rows]
    if len(all_rows) + len(quarantined_ids | {EXCLUDED_EMPTY_REFERENCE_ID}) != len(original_rows):
        raise ValueError('Non-exhaustive invalid-QA exclusion')
    cross_split = {
        f'{a}/{b}': overlap([r for ds in DATASETS for r in data[ds][a]],
                            [r for ds in DATASETS for r in data[ds][b]])
        for a, b in itertools.combinations(SPLITS, 2)
    }
    if any(n for counts in cross_split.values() for n in counts.values()):
        raise ValueError('Source split has image/case overlap')
    reference = Path(os.path.relpath(parent, output))
    refs = {ds: {s: (reference / ds / f'{s}.json').as_posix() for s in SPLITS}
            for ds in DATASETS}
    external_hashes = {refs[ds][s]: sha(parent / ds / f'{s}.json')
                       for ds in DATASETS for s in SPLITS}
    modified_splits = []
    counts = {}
    for ds in DATASETS:
        counts[ds] = {}
        for split in SPLITS:
            rows = data[ds][split]
            counts[ds][split] = {
                'images': len({r['image'] for r in rows}), 'qa_records': len(rows),
                'groups': len({r['group_id'] for r in rows}),
                'unique_pixel_hashes': len({r['pixel_sha256'] for r in rows}),
                'answer_type_counts': dict(Counter(r['answer_type'] for r in rows)),
            }
            if len(rows) != manifest['datasets'][ds][split]['qa_records']:
                refs[ds][split] = f'{ds}/{split}.json'
                modified_splits.append((ds, split))
    report = {
        'protocol': PROTOCOL,
        'seed': manifest['seed'], 'ratios': manifest['ratios'],
        'ratio_unit': manifest['ratio_unit'], 'path_base': 'this bundle directory',
        'source_bundle': reference.as_posix(),
        'source_manifest_sha256': sha(parent / 'manifest.json'),
        'source_assignment_fingerprint': manifest['assignment_fingerprint'],
        'assignment_fingerprint': hashlib.sha256(json.dumps(
            {r['id']: r['split'] for r in sorted(all_rows, key=lambda r: r['id'])},
            sort_keys=True).encode()).hexdigest(),
        'generator_sha256': sha(Path(__file__)),
        'dataset_files': refs, 'datasets': counts,
        'qa_records_original': len(original_rows),
        'qa_records_total': len(all_rows),
        'qa_by_dataset': dict(Counter(r['dataset'] for r in all_rows)),
        'qa_records_deleted_globally': 0, 'answers_rewritten': False,
        'qa_records_quarantined_from_experiment': len(quarantined_ids | {EXCLUDED_EMPTY_REFERENCE_ID}),
        'source_data_modified': False, 'split_assignments_changed': False,
        'multi_answer_policy': ('Quarantine only same-image/question yes/no contradictions; preserve other multi-answer records.'
                                if args.exclude_yes_no_conflicts else
                                'Preserve every source record; flag for review, do not infer errors.'),
        'binary_conflict_quarantine': {
            'enabled': args.exclude_yes_no_conflicts, 'groups': len(binary_conflicts),
            'qa_records': len(quarantined_ids),
            'qa_by_dataset': dict(Counter(r['dataset'] for r in original_rows if r['id'] in quarantined_ids)),
            'qa_by_split': dict(Counter(r['split'] for r in original_rows if r['id'] in quarantined_ids)),
            'key': 'dataset + decoded RGB SHA256 + lowercase/whitespace-normalized question',
            'answers': 'Require both literal yes and no after lowercase/whitespace normalization.',
            'audit': 'audit/binary_yes_no_conflicts.json' if args.exclude_yes_no_conflicts else None,
            'clinical_adjudication': False,
        },
        'empty_reference_exclusion': {
            'record_ids': [EXCLUDED_EMPTY_REFERENCE_ID], 'qa_records': 1,
            'qa_by_dataset': dict(Counter(r['dataset'] for r in empty_rows)),
            'qa_by_split': dict(Counter(r['split'] for r in empty_rows)),
            'reason': 'empty_reference_answer', 'audit': 'audit/empty_references.json',
            'scope': 'All four folds, including the held-out U pool.',
        },
        'duplicate_policy': 'Preserve source multiplicity, including identical QA rows.',
        'cross_dataset_policy': 'Only filter source-side overlap with the held-out dataset in that fold.',
        'cross_split_overlap': cross_split,
        'annotation_review': (reference / 'annotation_conflicts.json').as_posix(),
        'cross_dataset_review': (reference / 'cross_dataset_groups.json').as_posix(),
        'referenced_file_hashes': external_hashes,
        'limitations': [
            'Source-source duplicates remain in folds where neither overlapping dataset is held out.',
            'Fold-local source exclusions may slightly change the base 70/10/20 proportions.',
            'Known image/hash/MedPix/case identities are checked; complete patient independence is not established.',
            'PathVQA is the pinned 32632-record mirror; this does not recover the author original archive.',
            'This is a standalone data manifest; no training loader or running experiment is switched.'
        ], 'folds': [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.minimal-vlm-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'bundle'
        stage.mkdir()
        for ds, split in modified_splits:
            dump(stage / refs[ds][split], data[ds][split])
        if args.exclude_yes_no_conflicts:
            dump(stage / 'audit/binary_yes_no_conflicts.json', binary_conflicts)
        dump(stage / 'audit/empty_references.json', empty_rows)
        for index, target in enumerate(DATASETS):
            target_rows = [r for s in SPLITS for r in data[target][s]]
            target_groups = {r['group_id'] for r in target_rows}
            sources = [ds for ds in DATASETS if ds != target]
            fold = {'fold': index, 'held_out_dataset': target, 'source_datasets': sources,
                    'path_base': 'minimal split bundle root',
                    'source_train': {}, 'source_validation': {}, 'source_test': {},
                    'source_train_qa_counts': {}, 'source_exclusions': {}}
            kept_sources, exclusions = [], []
            for ds in sources:
                counts = {}
                for split in SPLITS:
                    rows = data[ds][split]
                    kept = [r for r in rows if r['group_id'] not in target_groups]
                    removed = [r for r in rows if r['group_id'] in target_groups]
                    if len(kept) + len(removed) != len(rows):
                        raise ValueError('Non-exhaustive fold partition')
                    counts[split] = len(removed)
                    path = refs[ds][split]
                    if removed:
                        path = f'fold_sources/held_out_{target}/{ds}/{split}.json'
                        dump(stage / path, kept)
                        if json.loads((stage / path).read_text()) != kept:
                            raise ValueError('Output changed source annotations')
                    fold[f'source_{split}'][ds] = path
                    if split == 'train':
                        fold['source_train_qa_counts'][ds] = len(kept)
                    kept_sources.extend(kept)
                    exclusions.extend({'record_id': r['id'], 'dataset': ds, 'split': split,
                                       'group_id': r['group_id'], 'image': r['image'],
                                       'reason': 'source_group_overlaps_this_fold_target'} for r in removed)
                if sum(counts.values()):
                    fold['source_exclusions'][ds] = counts
            fold['unseen_test'] = {
                'files': [refs[target][s] for s in SPLITS], 'qa_records': len(target_rows),
                'images': len({r['image'] for r in target_rows}),
                'usage': 'All target rows are U test only; never train, tune, or select models on target.'}
            fold['source_target_overlap'] = overlap(kept_sources, target_rows)
            if any(fold['source_target_overlap'].values()):
                raise ValueError(f'Target leakage remains for {target}')
            fold['sample_count_definition'] = 'Original retained training QA rows, including source multiplicity.'
            fold['exclusion_audit'] = f'audit/fold_{index}_{target}_exclusions.json'
            dump(stage / fold['exclusion_audit'], exclusions)
            fold_path = f'leave_one_dataset_out/fold_{index}_{target}.json'
            dump(stage / fold_path, fold)
            report['folds'].append({'path': fold_path, 'held_out_dataset': target,
                                    'source_qa_excluded': len(exclusions),
                                    'source_exclusions': fold['source_exclusions'],
                                    'source_target_overlap': fold['source_target_overlap']})
        readme = [
            ('# VLM 小改版：二值回答冲突隔离与逐折去泄露'
             if args.exclude_yes_no_conflicts else
             '# VLM 原始问答保留版：仅逐折排除源端泄露'), '',
            f'沿用已有图像／已知病例分组的7∶1∶2划分，保留{len(all_rows):,}条问答；来源共{len(original_rows):,}条。',
            '不重写问题或答案，不因开放式多答案删组，也不改变来源重复问答的采样权重。',
            '原始图像、来源标注和已有v1/v2/v3均不修改。', '',
            'manifest.json 的 dataset_files 给出本版本的实验清单；所有路径相对本目录。',
            '未发生变化的集合复用基础v1，发生冲突隔离的集合在本目录另存。',
            '训练应使用 leave_one_dataset_out/ 的逐折清单，不能跳过折内排除规则。',
            '其中只有与当前留出库有重叠的源端清单另存于 fold_sources/。', '',
            '| 数据集 | 保留QA |', '|---|---:|']
        readme += [f'| {ds} | {report["qa_by_dataset"][ds]:,} |' for ds in DATASETS]
        readme += ['', '## 留一折的必要排除', '',
                   '| U数据集 | 本折源端排除QA |', '|---|---:|']
        readme += [f'| {f["held_out_dataset"]} | {f["source_qa_excluded"]} |' for f in report['folds']]
        readme += ['', '每折目标端使用完成既定冲突隔离后的全部问答。折内过滤后不重新洗牌凑比例。',
                   '未留出VQA-RAD或VQA-Med-2019时，两者作为源客户端仍有已知重叠，按原始数据保留并披露。',
                   '开放式多答案记录保留；基础v1的annotation_conflicts.json保存原始审计。',
                   'PathVQA来源仍为固定32,632条的公开镜像，并非作者原始32,799条版本。',
                   '完整患者独立性、未知裁剪或缩放近重复未获证明。',
                   '本产物未修改训练入口、队列或已有实验结果。', '',
                   '复现：python dataset/VLM/prepare_minimal_source_splits.py '
                   + ('--exclude-yes-no-conflicts ' if args.exclude_yes_no_conflicts else '')
                   + '--output /tmp/vlm_minimal_reproduce', '']
        if args.exclude_yes_no_conflicts:
            readme += ['## 回答冲突处理', '',
                       f'仅隔离{len(binary_conflicts)}组同图同问yes/no矛盾，共{len(quarantined_ids)}条问答。',
                       '这些记录不进入训练、验证、测试或U评分；完整原记录保存在audit/binary_yes_no_conflicts.json。',
                       '这表示输入与标注存在不可唯一评分的矛盾，不是医学复核后选择了某个正确答案。',
                       '问题比较仅转小写并合并空白；不使用同义词合并、模糊匹配或模型判断。', '']
        readme += ['## 空参考答案处理', '',
                   f'排除空答案QA `{EXCLUDED_EMPTY_REFERENCE_ID}`；四个留一折及U均不使用该记录。',
                   '保留原始来源标注，完整排除记录见audit/empty_references.json；不删除图像或同图其他问答。',
                   '其余样本的内容、划分及顺序不变，不重新洗牌凑比例。', '']
        (stage / 'README.md').write_text('\n'.join(readme))
        report['output_file_hashes'] = {p.relative_to(stage).as_posix(): sha(p)
                                        for p in sorted(stage.rglob('*')) if p.is_file()}
        dump(stage / 'manifest.json', report)
        stage.rename(output)
    print(json.dumps({'output': str(output), 'qa_by_dataset': report['qa_by_dataset'],
                      'qa_records_total': report['qa_records_total'], 'folds': report['folds']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
