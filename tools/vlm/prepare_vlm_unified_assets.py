#!/usr/bin/env python3
"""Prepare pinned native model/tokenizer/processor/code assets; no dataset downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from util.vlm.protocol import ROOT, BACKBONES, VISION, sha256, json_write


def file_matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']: return False
    if entry.get('lfs'): return sha256(path) == entry['lfs']['sha256']
    content = path.read_bytes()
    return hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest() == entry['blobId']


def fetch(repository, revision, entry, folder, endpoint):
    path = folder/entry['rfilename']
    if file_matches(path, entry): return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.part')
    url = f'{endpoint}/{repository}/resolve/{revision}/{entry["rfilename"]}'
    for attempt in range(5):
        offset = temporary.stat().st_size if temporary.exists() else 0
        try:
            with requests.get(url, params={'offset':offset}, stream=True,
                    headers={'Range':f'bytes={offset}-'} if offset else {}, timeout=(30,60)) as response:
                response.raise_for_status()
                append = response.status_code == 206
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError('Incorrect resumed download range')
                with temporary.open('ab' if append else 'wb') as stream:
                    for chunk in response.iter_content(4*1024*1024): stream.write(chunk)
            if not file_matches(temporary, entry):
                if temporary.stat().st_size >= entry['size']: temporary.unlink()
                raise ValueError(f'Pinned file verification failed: {path.name}')
            temporary.replace(path)
            print(f'Ready {path}', flush=True)
            return
        except (requests.RequestException, ValueError):
            if attempt == 4: raise


def prepare_hub(spec, folder, endpoint, metadata_only=False, vision=False):
    existing=folder/'asset_manifest.json'
    if metadata_only and existing.exists():
        manifest=json.loads(existing.read_text())
        if (manifest.get('complete') and manifest.get('repository')==spec['model'] and
                manifest.get('revision')==spec['revision'] and all(
                    (folder/name).is_file() and sha256(folder/name)==record['sha256']
                    for name,record in manifest['files'].items())):
            print(f'Already complete: {folder}',flush=True)
            return
    response = requests.get(f'{endpoint}/api/models/{spec["model"]}/revision/{spec["revision"]}',
                            params={'blobs':'true'}, timeout=30)
    response.raise_for_status(); info=response.json()
    if info['sha'] != spec['revision']: raise ValueError('Remote revision differs from pinned revision')
    names = {e['rfilename']: e for e in info['siblings']}
    if vision:
        selected = ['config.json','preprocessor_config.json','pytorch_model.bin']
    else:
        selected = [n for n in names if '/' not in n and
                    (n.endswith('.json') or n.endswith('.model') or n.endswith('.safetensors'))]
    selected = [n for n in selected if not metadata_only or not n.endswith(('.bin','.safetensors'))]
    records = {}
    for name in sorted(selected):
        fetch(spec['model'], spec['revision'], names[name], folder, endpoint)
        records[name] = {'bytes':(folder/name).stat().st_size,'sha256':sha256(folder/name)}
    json_write(folder/'asset_manifest.json', {'repository':spec['model'],'revision':spec['revision'],
        'complete':not metadata_only,'files':records})


def prepare_code(spec, folder):
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git','clone',spec['source'],str(folder)],check=True)
        subprocess.run(['git','-C',str(folder),'checkout','--detach',spec['code_revision']],check=True)
    revision=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
    if revision != spec['code_revision']: raise ValueError(f'Existing source has a different revision: {folder}')
    subprocess.run(['git','-C',str(folder),'diff','--exit-code','HEAD','--','llava'],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=ROOT/'checkpoints/VLM')
    parser.add_argument('--backbones',nargs='+',choices=BACKBONES,default=list(BACKBONES))
    parser.add_argument('--endpoint',default='https://huggingface.co')
    parser.add_argument('--metadata_only',action='store_true',help='Small tokenizer/config downloads only; not ready for training')
    args=parser.parse_args()
    for backbone in args.backbones:
        spec=BACKBONES[backbone]
        prepare_code(spec,args.assets/'sources'/spec['source_dir'])
        prepare_hub(spec,args.assets/spec['model'].split('/')[-1],args.endpoint,args.metadata_only)
    prepare_hub(VISION,args.assets/VISION['model'].split('/')[-1],args.endpoint,args.metadata_only,vision=True)
    print('Metadata only: pretrained weights still required.' if args.metadata_only else 'All requested assets verified.')


if __name__=='__main__': main()
