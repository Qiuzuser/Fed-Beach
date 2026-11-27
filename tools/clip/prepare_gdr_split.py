#!/usr/bin/env python3
"""Prepare GDR 70/10/20 with intact patient/content groups and original labels."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datautil.clip.gdr_split import prepare_split, load_split, POLICY_NOTE
from util.clip.protocol import dataset_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=POLICY_NOTE)
    parser.add_argument('--data_root', type=Path, default=dataset_spec('gdr')['data_root'])
    parser.add_argument('--split_dir', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify_only', action='store_true',
                        help='Verify membership and rehash all files and decoded RGB pixels')
    args = parser.parse_args()
    if args.verify_only:
        frame, manifest, path = load_split(args.data_root, args.split_dir,
                                          verify_images=True, workers=args.workers)
    else:
        frame, manifest, path = prepare_split(args.data_root, args.split_dir, args.seed, args.workers)
    print(json.dumps({'manifest':str(path), 'images':len(frame), 'protocol':manifest['protocol'],
                      'policy_note':manifest['policy_note'], 'clients':manifest['clients'],
                      'verification':json.loads((path.parent/'verification.json').read_text())}, indent=2))


if __name__ == '__main__':
    main()
