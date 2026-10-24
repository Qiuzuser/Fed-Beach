#!/usr/bin/env python3
"""Prepare or verify the fixed Nuclei mixed-group 70/10/20 split."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datautil.sam.nuclei_split import DEFAULT_ROOT, DEFAULT_SPLIT_DIR, prepare_split, load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=DEFAULT_ROOT)
    parser.add_argument('--output', default=str(DEFAULT_SPLIT_DIR))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        _, manifest, _ = load_split(args.root, args.output, verify_content=True)
    else:
        _, manifest = prepare_split(args.root, args.output, args.seed, args.workers)
    print(json.dumps({'protocol': manifest['protocol'], 'clients': manifest['clients'],
                      'patient_disjoint': manifest['patient_disjoint'],
                      'limitations': manifest['limitations']}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
