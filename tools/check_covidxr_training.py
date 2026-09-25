#!/usr/bin/env python3
"""One-round real-image preflight of the actual 13-method launcher recipes.

Outputs are explicitly smoke checks, not benchmark scores. Each loader contains
one batch (32 distinct images), including every local class. Full retained image
hashes and split invariants are verified before constructing these subsets.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slot', type=int, default=0)
    parser.add_argument('--slots', type=int, default=1)
    options = parser.parse_args()
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import pandas as pd
    import main_leave_one_out as training
    from datautil.covidxr_shared5 import load_shared5
    from datautil.prepare_data import _covidxr_dataset, COVIDXR_TRAIN_TRANSFORM, COVIDXR_TEST_TRANSFORM
    from datautil.covidxr_split import SPLITS
    from util.clip_methods import CLIP_METHODS

    torch.set_num_threads(4)
    tasks = json.loads(options.plan.read_text())['tasks']
    first = tasks[0]['command']
    config = training.parse_args(first[first.index('main_leave_one_out.py') + 1:])
    root = Path(config.root_dir) / 'FL-COVID-XR'
    frame, manifest, manifest_path = load_shared5(root, config.covidxr_split_dir, True)

    def subset(part):
        selected = part.groupby('label', sort=True).head(2)
        extra = part.drop(selected.index).head(32 - len(selected))
        return pd.concat([selected, extra])

    def smoke_data(args):
        args.n_clients = 4
        args.num_classes = 5
        args.client_label_names = manifest['client_labels']
        args.global_label_names = args.label_names = manifest['global_labels']
        args.dataset_split_protocol = 'SMOKE_ONLY_ONE_BATCH_PER_SPLIT_' + manifest['protocol']
        args.dataset_split_seed = manifest['split_seed']
        args.dataset_split_manifest = str(manifest_path)
        args.preflight_only = True
        groups, selected_ids = [[], [], []], []
        for cid in range(4):
            local = frame[frame.client == cid]
            if cid == args.unseen_client:
                part = subset(local)
                args.unseen_data = torch.utils.data.DataLoader(
                    _covidxr_dataset(str(root), part, COVIDXR_TEST_TRANSFORM), batch_size=32)
                selected_ids.extend(part.sample_id.tolist())
                for group in groups:
                    group.append(None)
            else:
                for split, group in zip(SPLITS, groups):
                    part = subset(local[local.split == split])
                    selected_ids.extend(part.sample_id.tolist())
                    group.append(torch.utils.data.DataLoader(
                        _covidxr_dataset(str(root), part, COVIDXR_TRAIN_TRANSFORM if split == 'train' else COVIDXR_TEST_TRANSFORM),
                        batch_size=32, shuffle=split == 'train', num_workers=0))
        args.dataset_split_fingerprint = hashlib.sha256('\n'.join(selected_ids).encode()).hexdigest()
        return tuple(groups)

    training.get_data = lambda name: smoke_data
    options.output.mkdir(parents=True, exist_ok=True)
    report_path = options.output / f'slot{options.slot}.json'
    report = {'scope': 'SMOKE ONLY: 1 round, 32 images/loader, held-out client 2; not benchmark results',
              'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'complete': False, 'methods': []}
    report_path.write_text(json.dumps(report, indent=2))
    for method, *_ in CLIP_METHODS[options.slot::options.slots]:
        task = next(t for t in tasks if t['method'] == method and t['fold'] == 2)
        command = task['command']
        args = training.parse_args(command[command.index('main_leave_one_out.py') + 1:])
        args.iters = args.eval_every = args.min_train_rounds = args.checkpoint_every = 1
        args.patience = 0
        args.resume = False
        args.save_path = str(options.output / method)
        Path(args.save_path).mkdir(exist_ok=True)
        started = time.monotonic()
        print(f'PREFLIGHT START {method}', flush=True)
        results = training.run_single_experiment(args, 2)
        assert all(math.isfinite(results[key]) for key in ('A_G', 'A_P', 'A_U', 'O_bar'))
        base = Path(args.save_path) / f'{args.alg}_{args.model}_unseen2_seed{args.seed}'
        sizes = {}
        for suffix in ('.pth', '_last.pth', '_config.json', '_result.json', '_result.txt', '_metrics.csv'):
            path = Path(str(base) + suffix)
            assert path.is_file() and path.stat().st_size > 0, path
            sizes[suffix] = path.stat().st_size
        report['methods'].append({'method': method, 'passed': True, 'seconds': time.monotonic() - started,
                                   'checkpoint_bytes': sizes, 'efficiency': results['efficiency']})
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f'PREFLIGHT PASS {method}', flush=True)
        del results, args
        gc.collect()
        torch.cuda.empty_cache()
    report['complete'] = True
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
