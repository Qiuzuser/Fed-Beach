"""Reproduce the one-QA revision from fixed assignments, without re-splitting."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from datautil.common.split_common import SPLITS, sha256_file
from datautil.vlm.vlm_split import (CLIENT_NAMES, DEFAULT_SPLIT_DIR,
    EXCLUDED_EMPTY_REFERENCE_ID, materialize_bundle, load_fold)
from tools.vlm.prepare_vlm_data import validate
from tools.vlm.prepare_vlm_source_split import overlap


def main():
    old = PROJECT/'dataset/VLM/splits/70_10_20_seed0_minimal_no_binary_conflicts'
    new = DEFAULT_SPLIT_DIR
    if new.exists():
        raise FileExistsError(new)
    old_hashes = {str(p.relative_to(old)): sha256_file(p)
                  for p in old.rglob('*') if p.is_file()}
    old_manifest = json.loads((old/'manifest.json').read_text())
    base_manifest = json.loads((old/'audit/base_manifest.json').read_text())
    original_hashes = {item['path']: item['sha256'] for item in base_manifest['output_files']}
    source_hashes = {item['path']: sha256_file(PROJECT/'dataset/VLM'/item['path'])
                     for item in base_manifest['source_files']}
    inventory_refresh = []
    for item in base_manifest['source_files']:
        actual = source_hashes[item['path']]
        if actual != item['sha256']:
            # The earlier dataset cleanup removed unused datasets from this
            # inventory. Every retained image hash must still match the fixed QA.
            assert item['path'] == 'image_inventory.csv', item['path']
            with (PROJECT/'dataset/VLM'/item['path']).open() as stream:
                inventory = {r['path']: r['sha256'] for r in csv.DictReader(stream)}
            verified_images = set()
            for name in CLIENT_NAMES:
                if name == 'PathVQA':  # Has a separate, unchanged inventory.
                    continue
                for split in SPLITS:
                    for r in json.loads((old/f'{name}/{split}.json').read_text()):
                        assert inventory[r['image']] == r['image_sha256']
                        verified_images.add(r['image'])
            inventory_refresh.append({'path': item['path'], 'previous_sha256': item['sha256'],
                                      'current_sha256': actual, 'verified_images': len(verified_images)})
            item.update(sha256=actual, bytes=(PROJECT/'dataset/VLM'/item['path']).stat().st_size)
    quarantined = [r for group in json.loads((old/'audit/binary_yes_no_conflicts.json').read_text())
                   for r in group['records']]
    # Restore the already-audited v1 bytes as temporary input to the current
    # generator. Image/case grouping and random partitioning are never rerun.
    with tempfile.TemporaryDirectory(prefix='vlm_fixed_assignments_') as temporary:
        parent = Path(temporary)
        (parent/'manifest.json').write_text(json.dumps(base_manifest, ensure_ascii=False, indent=2) + '\n')
        for name in ('annotation_conflicts.json', 'cross_dataset_groups.json'):
            shutil.copy2(old/'audit'/name, parent/name)
        for name in CLIENT_NAMES:
            for split in SPLITS:
                relative = f'{name}/{split}.json'
                rows = json.loads((old/relative).read_text())
                rows += [r for r in quarantined if r['dataset'] == name and r['split'] == split]
                rows.sort(key=lambda r: r['id'])
                target = parent/relative
                target.parent.mkdir(exist_ok=True)
                target.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
                assert sha256_file(target) == original_hashes[relative], relative
        subprocess.run([sys.executable, str(PROJECT/'tools/vlm/prepare_vlm_source_split.py'),
                        '--parent', str(parent), '--output', str(new)], check=True,
                       stdout=subprocess.DEVNULL)
        materialize_bundle(new, parent)

    comparisons = []
    new_manifest = json.loads((new/'manifest.json').read_text())
    for name in CLIENT_NAMES:
        for split in SPLITS:
            relative = f'{name}/{split}.json'
            before = json.loads((old/relative).read_text())
            after = json.loads((new/relative).read_text())
            assert after == [r for r in before if r['id'] != EXCLUDED_EMPTY_REFERENCE_ID], relative
            assert {r['image'] for r in before} == {r['image'] for r in after}, relative
            assert all(r['answer'].strip() for r in after), relative
            comparisons.append({'path': relative, 'before': len(before), 'after': len(after),
                                'unchanged_rows_and_order': True, 'images_unchanged': True})
    removed = json.loads((new/'audit/empty_references.json').read_text())
    assert [r['id'] for r in removed] == [EXCLUDED_EMPTY_REFERENCE_ID]
    canonical_rows = json.loads((new/'SLAKE-EN/train.json').read_text())
    same_image = sum(r['image'] == removed[0]['image'] for r in canonical_rows)
    for unseen in range(4):
        sources, target, _ = load_fold(unseen=unseen)
        old_fold = json.loads((old/old_manifest['folds'][unseen]['path']).read_text())
        old_target = [r for f in old_fold['unseen_test']['files'] for r in json.loads((old/f).read_text())]
        assert target == [r for r in old_target if r['id'] != EXCLUDED_EMPTY_REFERENCE_ID]
        for name, parts in sources.items():
            for split, rows in parts.items():
                before = json.loads((old/old_fold['source_'+split][name]).read_text())
                assert rows == [r for r in before if r['id'] != EXCLUDED_EMPTY_REFERENCE_ID]
        all_sources = [r for parts in sources.values() for rows in parts.values() for r in rows]
        assert not any(overlap(all_sources, target).values())
        for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
            assert not any(overlap([r for parts in sources.values() for r in parts[a]],
                                   [r for parts in sources.values() for r in parts[b]]).values())
    assert old_hashes == {str(p.relative_to(old)): sha256_file(p)
                          for p in old.rglob('*') if p.is_file()}
    for relative, digest in source_hashes.items():
        assert sha256_file(PROJECT/'dataset/VLM'/relative) == digest
    report = {'excluded_record_id': EXCLUDED_EMPTY_REFERENCE_ID,
              'previous_manifest_sha256': sha256_file(old/'manifest.json'),
              'new_manifest_sha256': sha256_file(new/'manifest.json'),
              'source_annotations_unchanged': True, 'previous_bundle_unchanged': True,
              'fixed_assignments_restored_from_verified_bytes': True,
              'previous_cleanup_inventory_manifest_refresh': inventory_refresh,
              'same_image_remaining_qa': same_image, 'canonical_comparisons': comparisons,
              'all_four_folds_equal_previous_minus_excluded_qa': True,
              'all_four_folds_image_case_overlap_checks_passed': True,
              'validation': validate()}
    (Path(__file__).parent/'verification.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'removed': EXCLUDED_EMPTY_REFERENCE_ID,
                     'same_image_remaining_qa': same_image,
                     'total_QA': new_manifest['qa_records_total'],
                     'canonical_files_verified': len(comparisons), 'folds_verified': 4}, indent=2))


if __name__ == '__main__':
    main()
