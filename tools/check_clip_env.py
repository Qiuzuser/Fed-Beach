#!/usr/bin/env python3
"""Check cached CLIP models on CUDA using synthetic data, without training a run.

Usage: source tools/activate_clip_env.sh && python tools/check_clip_env.py
This checks model construction, BF16 forward/backward and an SGD update. It
does not exercise the federated algorithms, search procedures or real datasets.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from util.clip_methods import CLIP_METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=[row[0] for row in CLIP_METHODS],
                        default=[row[0] for row in CLIP_METHODS])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--report', type=Path,
                        default=ROOT / '.cache/clip-environment/gpu-smoke.json')
    options = parser.parse_args()

    # Set these before importing Transformers/OpenCLIP: missing cache must fail.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
    os.environ.setdefault('HF_HUB_CACHE', str(Path(os.environ['HF_HOME']) / 'hub'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    import torch
    import torch.nn.functional as F
    from main_leave_one_out import parse_args
    from util.modelsel import modelsel

    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = torch.device(options.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This check requires a CUDA GPU')
    report = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version.split()[0], 'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda, 'offline': True,
        'synthetic_data': True, 'batch_size': 2,
        'scope': 'Model environment only; no federated training or data validation',
        'complete': False, 'gpus': [], 'models': [],
    }
    options.report.parent.mkdir(parents=True, exist_ok=True)

    def save_report():
        options.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    save_report()
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f'GPU {index} does not support BF16')
            x = torch.randn(128, 128, device=f'cuda:{index}', requires_grad=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = (x @ x.T).float().square().mean()
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
            torch.cuda.synchronize()
            gpu = {'index': index, 'name': torch.cuda.get_device_name(index),
                   'capability': list(torch.cuda.get_device_capability(index)),
                   'bf16_forward_backward': True}
            report['gpus'].append(gpu)
            print(f'GPU {index}: {gpu["name"]}, BF16 forward/backward passed', flush=True)
            del x, loss
            torch.cuda.empty_cache()
        save_report()

    torch.cuda.set_device(device)
    for method in options.methods:
        started = time.monotonic()
        print(f'Checking {method} from the offline model cache...', flush=True)
        args = parse_args(['--alg', method, '--device', str(device)])
        args.n_clients, args.unseen_client = 1, -1
        args.label_names = ['melanoma', 'nevus', 'basal cell carcinoma']
        args.num_classes = len(args.label_names)
        model, clients, _ = modelsel(args, device)
        del clients
        if method == 'clipast':
            # Fixed tensors for an environment check; this is not AST search.
            model.select_parameters([name for names in model.ast_blocks.values()
                                     for name in names[:args.ast_top_k]])
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        images = torch.randn(2, 3, 224, 224, device=device)
        labels = torch.tensor([0, 1], device=device)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                    lr=1e-3)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(images)
            # FedPGP returns three text feature tensors followed by logits.
            logits = output[-1] if isinstance(output, tuple) else output
            assert logits.shape == (2, args.num_classes)
            assert torch.isfinite(logits).all()
            loss = F.cross_entropy(logits.float(), labels)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [(name, p) for name, p in model.named_parameters()
                     if p.requires_grad and p.grad is not None]
        assert gradients, f'{method}: no gradients'
        assert all(torch.isfinite(p.grad).all().item() for _, p in gradients)
        changed_name, changed_parameter = next(
            (name, p) for name, p in gradients if p.grad.abs().max().item() > 0)
        before = changed_parameter.detach().clone()
        optimizer.step()
        assert not torch.equal(before, changed_parameter), f'{method}: no parameter update'
        assert all(torch.isfinite(p).all().item() for _, p in gradients)
        torch.cuda.synchronize(device)
        entry = {
            'method': method, 'model': args.model, 'device': str(device),
            'loss': loss.item(), 'finite_gradients': True, 'optimizer_step': 'SGD',
            'updated_parameter': changed_name,
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'peak_allocated_GiB': torch.cuda.max_memory_allocated(device) / 1024 ** 3,
            'elapsed_seconds': time.monotonic() - started,
        }
        report['models'].append(entry)
        save_report()
        print(f'{method}: passed (loss={entry["loss"]:.4f})', flush=True)
        del model, optimizer, images, labels, output, logits, loss
        del gradients, changed_parameter, before
        gc.collect()
        torch.cuda.empty_cache()

    report['complete'] = True
    save_report()
    print(f'Passed {len(report["models"])} model checks. Report: {options.report}', flush=True)


if __name__ == '__main__':
    main()
