#!/usr/bin/env python3
"""Clean Fed-ISIC2019 and persist lesion-disjoint train/validation/test 70/10/20."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datautil.clip.isic_split import DEFAULT_DIRECTORY, load_split, prepare_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True,
                        help='fed-isic2019 directory containing data/ and source_metadata/')
    parser.add_argument('--output', type=Path, help='Default: ROOT/' + DEFAULT_DIRECTORY)
    parser.add_argument('--seed', type=int, default=0, help='Fixed data preparation seed, independent of training')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only:
        _, manifest, _ = load_split(args.root, args.output)
    else:
        _, manifest = prepare_split(args.root, args.output, args.seed, args.workers)
    print(json.dumps({'protocol': manifest['protocol'], 'audit': manifest['audit'],
                      'clients': {cid: {s: v['images'] for s, v in c['splits'].items()}
                                  for cid, c in manifest['clients'].items()}}, indent=2))


if __name__ == '__main__':
    main()
