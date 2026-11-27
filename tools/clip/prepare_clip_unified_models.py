#!/usr/bin/env python3
"""Fetch pinned public model assets; training itself only reads local files."""
import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import sys

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from util.clip.protocol import DEFAULT_ASSETS, json_write, sha256_file

BIOMED_REPO = 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
BIOMED_REVISION = '9f341de24bfb00180f1b847274256e9b65a3a32e'
BERT_REPO = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract'
BERT_REVISION = 'd673b8835373c6fa116d6d8006b33d48734e305d'
OPENAI_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
OPENAI_URL = f'https://openaipublic.azureedge.net/clip/models/{OPENAI_SHA}/ViT-B-16.pt'


def download(url, path, expected_sha=None, expected_size=None):
    path = Path(path)
    if path.exists() and (expected_size is None or path.stat().st_size == expected_size):
        actual = sha256_file(path)
        if expected_sha is None or actual == expected_sha:
            return {'path': path.name, 'bytes': path.stat().st_size, 'sha256': actual, 'url': url}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix+'.part')
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        request_url = url + ('&' if '?' in url else '?') + f'offset={offset}'
        try:
            with requests.get(request_url, headers=headers, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    content_range = response.headers.get('Content-Range', '')
                    if not content_range.startswith(f'bytes {offset}-'):
                        raise RuntimeError('Server returned a different byte range')
                    total = int(content_range.split('/')[-1])
                else:
                    offset = 0
                    total = int(response.headers.get('Content-Length', '0')) or expected_size
                with partial.open('ab' if offset else 'wb') as stream:
                    for chunk in response.iter_content(4*1024*1024):
                        stream.write(chunk)
            if total is not None and partial.stat().st_size != total:
                continue
            actual = sha256_file(partial)
            if expected_size is not None and partial.stat().st_size != expected_size:
                raise RuntimeError('Downloaded size disagrees with pinned metadata')
            if expected_sha is not None and actual != expected_sha:
                raise RuntimeError('Downloaded SHA256 disagrees with pinned metadata')
            partial.replace(path)
            print(f'Ready {path.name} ({path.stat().st_size} bytes)', flush=True)
            return {'path': path.name, 'bytes': path.stat().st_size, 'sha256': actual, 'url': url}
        except requests.RequestException:
            if attempt == 7:
                raise
    raise RuntimeError(f'Incomplete download: {path}')


@lru_cache(maxsize=None)
def hf_metadata(repo, revision):
    response = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}',
                            params={'blobs': 'true'}, timeout=30)
    response.raise_for_status()
    info = response.json()
    if info['sha'] != revision:
        raise ValueError('Unexpected Hugging Face revision')
    return {entry['rfilename']: entry for entry in info['siblings']}


def hf_file(repo, revision, name, directory):
    url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    meta = hf_metadata(repo, revision)[name]
    return download(url, directory/name, expected_sha=meta.get('lfs', {}).get('sha256'),
                    expected_size=meta.get('size'))


def prepare_cached_biomed(assets, cache_root):
    medical = assets/'biomedclip'
    snapshots = (
        (BIOMED_REPO, BIOMED_REVISION, ('open_clip_config.json', 'open_clip_pytorch_model.bin')),
        (BERT_REPO, BERT_REVISION, ('config.json', 'tokenizer_config.json', 'vocab.txt')),
    )
    files = []
    for repo, revision, names in snapshots:
        snapshot = cache_root/('models--'+repo.replace('/', '--'))/'snapshots'/revision
        for name in names:
            source = snapshot/name
            if not source.is_file():
                raise FileNotFoundError(f'Missing pinned cached asset: {source}')
            destination = medical/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() or sha256_file(destination) != sha256_file(source):
                shutil.copy2(source, destination)
            files.append({'path': name, 'bytes': destination.stat().st_size,
                          'sha256': sha256_file(destination), 'source': str(source.resolve())})
    json_write(medical/'manifest.json', {'backbone': 'biomedclip', 'repository': BIOMED_REPO,
        'revision': BIOMED_REVISION, 'text_config_repository': BERT_REPO,
        'text_config_revision': BERT_REVISION,
        'created_at': datetime.now(timezone.utc).isoformat(), 'files': files})
    print(f'Cached BiomedCLIP ready under {medical}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    parser.add_argument('--offline-biomed-cache', type=Path,
                        help='Prepare only BiomedCLIP from existing Hugging Face hub snapshots')
    parser.add_argument('--openai-only', action='store_true',
                        help='Download and verify only the pinned OpenAI CLIP TorchScript asset')
    args = parser.parse_args()
    if args.offline_biomed_cache:
        prepare_cached_biomed(args.assets, args.offline_biomed_cache)
        return
    if not args.openai_only:
        medical = args.assets/'biomedclip'
        files = [hf_file(BIOMED_REPO, BIOMED_REVISION, name, medical) for name in (
            'open_clip_config.json', 'open_clip_pytorch_model.bin', 'tokenizer_config.json',
            'tokenizer.json', 'special_tokens_map.json', 'vocab.txt')]
        files.append(hf_file(BERT_REPO, BERT_REVISION, 'config.json', medical))
        json_write(medical/'manifest.json', {'backbone': 'biomedclip', 'repository': BIOMED_REPO,
            'revision': BIOMED_REVISION, 'text_config_repository': BERT_REPO, 'text_config_revision': BERT_REVISION,
            'created_at': datetime.now(timezone.utc).isoformat(), 'files': files})
    general = args.assets/'openai_clip'
    files = [download(OPENAI_URL, general/'ViT-B-16.pt', expected_sha=OPENAI_SHA)]
    json_write(general/'manifest.json', {'backbone': 'openai_clip', 'repository': 'openai/CLIP',
        'weight_identity': OPENAI_SHA, 'created_at': datetime.now(timezone.utc).isoformat(), 'files': files})
    print(f'OpenAI CLIP ready under {general}' if args.openai_only else
          f'Both backbones ready under {args.assets}', flush=True)


if __name__ == '__main__':
    main()
