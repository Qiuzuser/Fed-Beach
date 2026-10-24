#!/usr/bin/env python3
"""Validate the approved four-dataset VQA bundle, or rebuild it from local sources."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from datautil.vlm.vlm_split import (ROOT, DEFAULT_SPLIT_DIR, CLIENT_NAMES, EXPECTED_QA,
                                EXPECTED_IMAGES, load_manifest, load_fold, materialize_bundle)
from datautil.common.split_common import SPLITS


def validate(root=ROOT, split_dir=DEFAULT_SPLIT_DIR):
    manifest, path = load_manifest(split_dir)
    datasets = {}
    for name in CLIENT_NAMES:
        parts = {split: json.loads((path.parent / manifest['dataset_files'][name][split]).read_text()) for split in SPLITS}
        images = {r['image'] for rows in parts.values() for r in rows}
        if tuple(len(parts[s]) for s in SPLITS) != EXPECTED_QA[name] or len(images) != EXPECTED_IMAGES[name]:
            raise ValueError(f'Approved image/QA counts differ: {name}')
        datasets[name] = {'images': len(images), **{s: len(parts[s]) for s in SPLITS}}
    folds = []
    for unseen in range(4):
        sources, target, metadata = load_fold(root, split_dir, unseen)
        folds.append({'held_out': metadata['held_out_dataset'], 'U': len(target),
                      'source_train': {name: len(parts['train']) for name, parts in sources.items()},
                      'source_exclusions': metadata['source_exclusions']})
    return {'datasets': datasets, 'total_images': sum(x['images'] for x in datasets.values()),
            'total_QA': sum(sum(x[s] for s in SPLITS) for x in datasets.values()), 'folds': folds,
            'manifest': str(path), 'self_contained': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--split_dir', type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument('--rebuild', action='store_true', help='Generate a separate bundle from the four local source datasets')
    parser.add_argument('--output', type=Path, help='New output directory for --rebuild; existing output is never replaced')
    args = parser.parse_args()
    directory = args.split_dir
    if args.rebuild:
        if args.output is None or args.output.exists():
            parser.error('--rebuild requires a new --output directory')
        if args.root.resolve() != ROOT.resolve():
            parser.error('Rebuilding uses the pinned sources under dataset/VLM; validation accepts an alternate --root')
        directory = args.output.resolve()
        with tempfile.TemporaryDirectory(prefix='vlm_base_split_') as temporary:
            base = Path(temporary) / 'base'
            subprocess.run([sys.executable, str(PROJECT/'tools/vlm/prepare_vlm_base_split.py'), '--output', str(base)], check=True)
            subprocess.run([sys.executable, str(PROJECT/'tools/vlm/prepare_vlm_source_split.py'), '--parent', str(base),
                            '--exclude-yes-no-conflicts', '--output', str(directory)], check=True)
            materialize_bundle(directory, base)
    print(json.dumps(validate(args.root, directory), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
