#!/usr/bin/env python3
"""Create a separate QU group-stratified split for complete-class BACC."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datautil.covidxr_shared5 import prepare_qu_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    manifest, path = prepare_qu_split(args.root, args.source, args.output, args.seed)
    print(json.dumps({'manifest': str(path), 'assignments_sha256': manifest['assignments_sha256'],
                      'summary': manifest['summary'],
                      'identity_limitations': manifest['identity_limitations']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
