#!/usr/bin/env python3
"""Verify the retained Nuclei split and binary label arrays; never rewrite labels."""
import argparse
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import numpy as np
from datautil.sam.nuclei_split import DEFAULT_ROOT, DEFAULT_SPLIT_DIR, CLIENTS, load_split, label_metadata


def verify(root, split_dir, workers=4):
    frame, manifest, path = load_split(root, split_dir)
    def inspect(row):
        image = np.load(Path(root)/row.client/'data_npy'/row.filename, mmap_mode='r', allow_pickle=False)
        label = np.load(Path(root)/row.client/'label_npy'/row.filename, mmap_mode='r', allow_pickle=False)
        if image.shape != (1024,1024,3) or label.shape != (256,256,1) or not np.isin(label,[0,1]).all():
            raise ValueError(f'Invalid Nuclei RGB/binary mask: {row.client}/{row.filename}')
        return 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = sum(pool.map(inspect, frame.itertuples()))
    return {'images_checked': checked, 'clients': CLIENTS, 'labels': label_metadata(),
            'manifest': str(path), 'assignments_sha256': manifest['assignments_sha256']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(DEFAULT_ROOT));p.add_argument('--split_dir',type=Path,default=DEFAULT_SPLIT_DIR)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--output',type=Path)
    args=p.parse_args();result=verify(args.root,args.split_dir,args.workers)
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:args.output.write_text(text)
    print(text)


if __name__=='__main__':main()
