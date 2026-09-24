#!/usr/bin/env python3
"""Audit QU/GZ/UMontreal/RSNA and create a fixed split without changing originals."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datautil.covidxr_split import DEFAULT_DIRECTORY, audit_images, find_duplicate_edges, prepare_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='FL-COVID-XR directory containing the four sources')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--patient-map', type=Path, help='Verified relative_path,patient_key,evidence CSV')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--match-only', action='store_true')
    args = parser.parse_args()
    output = args.output or args.root / DEFAULT_DIRECTORY
    frame, audit = audit_images(args.root, output, args.workers, args.patient_map)
    if args.audit_only:
        return
    edges, duplicate_audit = find_duplicate_edges(frame, output)
    if not args.match_only:
        prepare_split(args.root, output, frame, audit, edges, duplicate_audit)


if __name__ == '__main__':
    main()
