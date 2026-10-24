"""The four approved VQA datasets and their fixed, fold-specific manifests."""
import json
import shutil
from pathlib import Path

from datautil.common.split_common import SPLITS, sha256_file

ROOT = Path(__file__).resolve().parents[2] / 'dataset' / 'VLM'
CLIENT_NAMES = ('SLAKE-EN', 'VQA-RAD', 'VQA-Med-2019', 'PathVQA')
DEFAULT_SPLIT_DIR = ROOT / 'splits' / '70_10_20_seed0_no_binary_conflicts_nonempty_v3'
PROTOCOL = 'vlm_original_qa_no_binary_conflicts_nonempty_fold_exclusion_70_10_20_v3'
EXCLUDED_EMPTY_REFERENCE_ID = 'SLAKE-EN:train:001622'
EXPECTED_QA = {'SLAKE-EN': (4922, 704, 1406), 'VQA-RAD': (1572, 225, 451),
               'VQA-Med-2019': (10705, 1529, 3058), 'PathVQA': (22815, 3261, 6524)}
EXPECTED_IMAGES = {'SLAKE-EN': 642, 'VQA-RAD': 314, 'VQA-Med-2019': 4200, 'PathVQA': 4288}


def materialize_bundle(directory, parent):
    """Copy inherited QA bytes into the chosen bundle before retiring old splits."""
    directory, parent = Path(directory).resolve(), Path(parent).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    replacements = {}
    for name in CLIENT_NAMES:
        for split in SPLITS:
            previous = manifest['dataset_files'][name][split]
            relative = f'{name}/{split}.json'
            source = (directory / previous).resolve()
            destination = directory / relative
            if source != destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            replacements[previous] = relative
            manifest['dataset_files'][name][split] = relative
    for row in manifest['folds']:
        path = directory / row['path']
        fold = json.loads(path.read_text())
        for split in SPLITS:
            fold['source_' + split] = {name: replacements.get(value, value)
                                      for name, value in fold['source_' + split].items()}
        fold['unseen_test']['files'] = [replacements.get(value, value) for value in fold['unseen_test']['files']]
        path.write_text(json.dumps(fold, ensure_ascii=False, indent=2) + '\n')
    (directory / 'audit').mkdir(exist_ok=True)
    shutil.copy2(parent / 'manifest.json', directory / 'audit/base_manifest.json')
    for name in ('annotation_conflicts.json', 'cross_dataset_groups.json'):
        if (parent / name).exists():
            shutil.copy2(parent / name, directory / 'audit' / name)
    manifest.update(self_contained=True, layout_version=2, source_bundle=None,
                    source_manifest='audit/base_manifest.json',
                    annotation_review='audit/annotation_conflicts.json',
                    cross_dataset_review='audit/cross_dataset_groups.json',
                    referenced_file_hashes={relative: sha256_file(directory / relative)
                                           for relative in replacements.values()})
    readme = (directory / 'README.md').read_text()
    readme = readme.replace('原始图像、来源标注和已有v1/v2/v3均不修改。', '原始图像和来源标注保留；当前活动划分只保留本版本。')
    readme = readme.replace('未发生变化的集合复用基础v1，发生冲突隔离的集合在本目录另存。',
                            '全部12份基础清单均保存在本目录，不依赖其他划分目录；原基础manifest保存在audit/base_manifest.json。')
    readme = readme.replace('基础v1的annotation_conflicts.json', 'audit/annotation_conflicts.json')
    readme = readme.replace('本产物未修改训练入口、队列或已有实验结果。', '训练加载器按四个数据集留一，读取本目录的逐折排除规则。')
    readme = readme.replace('python dataset/VLM/prepare_minimal_source_splits.py --exclude-yes-no-conflicts --output /tmp/vlm_minimal_reproduce',
                            'python tools/vlm/prepare_vlm_data.py --rebuild --output /tmp/vlm_minimal_reproduce')
    (directory / 'README.md').write_text(readme)
    manifest['output_file_hashes'] = {str(p.relative_to(directory)): sha256_file(p)
        for p in sorted(directory.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    (directory / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


def bundle_path(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f'VQA split must be self-contained: {relative}')
    return path


def load_manifest(directory=None):
    directory = Path(directory or DEFAULT_SPLIT_DIR).resolve()
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest['protocol'] != PROTOCOL or set(manifest['datasets']) != set(CLIENT_NAMES):
        raise ValueError('Expected the approved four-dataset nonempty-reference VLM split (v3)')
    for name, counts in EXPECTED_QA.items():
        if tuple(manifest['datasets'][name][split]['qa_records'] for split in SPLITS) != counts:
            raise ValueError(f'VQA counts differ from the approved table: {name}')
    for relative, digest in manifest['output_file_hashes'].items():
        if sha256_file(bundle_path(directory, relative)) != digest:
            raise ValueError(f'VQA split checksum mismatch: {relative}')
    return manifest, path


def load_fold(root=ROOT, directory=None, unseen=0, verify_images=True):
    if unseen not in range(4):
        raise ValueError('VLM held-out dataset must be 0..3')
    directory = directory or Path(root) / 'splits' / DEFAULT_SPLIT_DIR.name
    manifest, path = load_manifest(directory)
    directory = path.parent
    fold_path = bundle_path(directory, manifest['folds'][unseen]['path'])
    fold = json.loads(fold_path.read_text())
    target = CLIENT_NAMES[unseen]
    visible = [name for name in CLIENT_NAMES if name != target]
    if fold['held_out_dataset'] != target or fold['source_datasets'] != visible:
        raise ValueError('VLM fold client ordering differs from its held-out dataset')
    root = Path(root).resolve()

    def read(relative, name):
        rows = json.loads(bundle_path(directory, relative).read_text())
        if not rows or any(row['dataset'] != name for row in rows):
            raise ValueError(f'Empty or mixed-dataset VQA records: {relative}')
        for row in rows:
            if not isinstance(row.get('answer'), str) or not row['answer'].strip():
                raise ValueError(f'Empty VQA reference answer: {row["id"]}')
            image = (root / row['image']).resolve()
            if not image.is_relative_to(root) or (verify_images and not image.is_file()):
                raise ValueError(f'Missing or unsafe VQA image: {image}')
        return rows

    sources = {name: {split: read(fold['source_' + split][name], name) for split in SPLITS}
               for name in visible}
    target_rows = [row for relative in fold['unseen_test']['files'] for row in read(relative, target)]
    if len(target_rows) != sum(EXPECTED_QA[target]):
        raise ValueError('U must contain all retained QA records from the held-out dataset')
    target_images = {row['pixel_sha256'] for row in target_rows}
    if any(row['pixel_sha256'] in target_images for splits in sources.values()
           for rows in splits.values() for row in rows):
        raise ValueError('Source/held-out image overlap in VLM fold')
    for name in visible:
        if len(sources[name]['train']) != fold['source_train_qa_counts'][name]:
            raise ValueError('Fold training sample weights do not match the retained QA counts')
    metadata = {'protocol': manifest['protocol'], 'manifest': str(path),
                'manifest_sha256': sha256_file(path), 'fold_sha256': sha256_file(fold_path),
                'held_out_dataset': target, 'held_out_client': unseen,
                'visible_datasets': visible, 'source_exclusions': fold['source_exclusions'],
                'retained_dataset_counts': manifest['datasets']}
    return sources, target_rows, metadata
