#!/usr/bin/env python3
"""Prepare a fixed patient-disjoint 80/10/10 split; never move the PNGs."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datautil.camelyon_split import DEFAULT_DIRECTORY, audit_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing metadata.csv and patches/')
    parser.add_argument('--output', type=Path, help='Default: ROOT/' + DEFAULT_DIRECTORY)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    output = args.output or args.root / DEFAULT_DIRECTORY
    metadata, audit = audit_images(args.root, output, workers=args.workers)
    if not args.audit_only:
        from datautil.camelyon_split import prepare_split
        prepare_split(metadata, audit, output)


if __name__ == '__main__':
    main()
