#!/usr/bin/env python3
"""Check one real training batch and answer generation before a long VLM run."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class OneBatch:
    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alg', required=True)
    parser.add_argument('--report', type=Path, required=True)
    options = parser.parse_args()
    import numpy as np
    import torch
    from main_vlm import parse_args
    from alg.algs_vlm import get_vlm_algorithm
    from datautil.prepare_data_vlm import fed_slake_vlm

    args = parse_args(['--alg', options.alg, '--model_name', os.environ['VLM_MODEL'],
                       '--root_dir', os.environ['VLM_DATA_ROOT']])
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train, _, _ = fed_slake_vlm(args)
    args.train_sample_counts = [len(loader.dataset) for loader in train]
    batch = next(iter(train[0]))
    started = time.monotonic()
    algorithm = get_vlm_algorithm(args.alg)(args)
    print(f'PREFLIGHT {args.alg}: train one batch of {len(batch[0])} real SLAKE samples', flush=True)
    loss, _ = algorithm.client_train(0, OneBatch(batch), 0, 0)
    if not math.isfinite(float(loss)):
        raise FloatingPointError(f'Non-finite loss: {loss}')
    sample = tuple([items[0]] for items in batch)
    print(f'PREFLIGHT {args.alg}: evaluate one sample', flush=True)
    eval_loss, accuracy = algorithm.client_eval(0, OneBatch(sample))
    report = {'algorithm': args.alg, 'batch_size': args.batch,
              'training_loss': float(loss), 'sample_eval_loss': float(eval_loss),
              'sample_em_acc': float(accuracy), 'passed': True,
              'elapsed_seconds': time.monotonic() - started,
              'efficiency': algorithm.efficiency_snapshot(),
              'scope': 'one batch, client C0; temporary training state, no benchmark result'}
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
