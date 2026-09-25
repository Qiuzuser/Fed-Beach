#!/usr/bin/env python3
"""Download pinned SLAKE/VQA-RAD snapshots through a mirror and prepare local Arrow files.

Usage: source tools/activate_vlm_env.sh && python tools/prepare_vlm_data.py
Preserves all original splits and languages; client partitioning stays in the loader.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

from huggingface_hub import HfApi, snapshot_download
import pyarrow as pa
import pyarrow.parquet as pq


SOURCES = (
    ('BoKelvin/SLAKE', 'a9083ce6c34ac3ffb17671a605962924d8a8f9e9',
     'SLAKE', 'BoKelvin___slake'),
    ('HongyiPeng/VQA-RAD', 'a0fbd13cd8f4552b18fa69cdc217330deea9a737',
     'VQA-RAD', 'HongyiPeng___vqa-rad'),
)


def download_and_verify(repo, revision, directory, endpoint):
    info = HfApi(endpoint=endpoint).dataset_info(repo, revision=revision, files_metadata=True)
    snapshot_download(repo, repo_type='dataset', revision=revision, endpoint=endpoint,
                      local_dir=str(directory), max_workers=4)
    manifest = {'repository': repo, 'revision': revision, 'endpoint': endpoint, 'files': []}
    for remote in info.siblings:
        path = directory / remote.rfilename
        if path.stat().st_size != remote.size:
            raise ValueError(f'File size mismatch: {path}')
        sha256 = hashlib.sha256()
        git_blob = hashlib.sha1(f'blob {remote.size}\0'.encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                sha256.update(chunk)
                git_blob.update(chunk)
        actual = sha256.hexdigest() if remote.lfs else git_blob.hexdigest()
        expected = remote.lfs.sha256 if remote.lfs else remote.blob_id
        if actual != expected:
            raise ValueError(f'Hub checksum mismatch: {path}')
        manifest['files'].append({'path': remote.rfilename, 'size': remote.size,
                                  'sha256': sha256.hexdigest()})
    manifest['verified'] = True
    (directory / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{repo}: all downloaded files verified', flush=True)


def write_arrow(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.arrow.partial')
    with pa.OSFile(str(temporary), 'wb') as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    with pa.ipc.open_stream(str(temporary)) as reader:
        if not reader.read_all().equals(table):
            raise ValueError(f'Arrow round-trip mismatch: {path}')
    temporary.replace(path)
    print(f'{path.name}: {table.num_rows} records', flush=True)
    return table.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=os.environ.get('VLM_DATA_ROOT', '/root/autodl-tmp/database'))
    parser.add_argument('--endpoint', default='https://hf-mirror.com')
    args = parser.parse_args()
    root = args.root.resolve()
    counts = {}
    for repo, revision, folder, namespace in SOURCES:
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        print(f'Preparing {repo} via {args.endpoint} at {directory}', flush=True)
        download_and_verify(repo, revision, directory, args.endpoint)
        cache = directory / namespace / 'default' / '0.0.0' / revision
        counts[folder] = {}
        if folder == 'SLAKE':
            with zipfile.ZipFile(directory / 'imgs.zip') as archive:
                bad_file = archive.testzip()
                if bad_file:
                    raise ValueError(f'Corrupt archive member: {bad_file}')
                for member in archive.infolist():
                    if not member.filename.startswith('imgs/'):
                        continue
                    destination = (directory / member.filename).resolve()
                    if not destination.is_relative_to(directory / 'imgs'):
                        raise ValueError(f'Invalid archive path: {member.filename}')
                    archive.extract(member, directory)
            for split in ('train', 'validation', 'test'):
                rows = json.loads((directory / f'{split}.json').read_text())
                columns = sorted({key for row in rows for key in row})
                table = pa.Table.from_pylist([{key: row.get(key) for key in columns} for row in rows])
                counts[folder][split] = write_arrow(table, cache / f'slake-{split}.arrow')
        else:
            for split in ('train', 'test'):
                table = pq.read_table(directory / 'data' / f'{split}-00000-of-00001.parquet')
                counts[folder][split] = write_arrow(table, cache / f'vqa-rad-{split}.arrow')
    report = {'endpoint': args.endpoint, 'root': str(root), 'original_split_counts': counts,
              'preserve_languages': True, 'preserve_splits': True}
    (root / 'vlm-data-preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
