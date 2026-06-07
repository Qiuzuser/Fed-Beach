#!/usr/bin/env python3
"""
Real-time progress monitor for Fed-ISIC2019 Benchmark.
Shows completion status and metrics for all 84 experiments (14 methods × 6 Leave-One-Out runs).
"""

import os
import re
import glob
import time
from datetime import datetime
from collections import defaultdict

# Define all methods
METHODS = [
    'zeroshot', 'fedavg_fullft', 'promptfl', 'fedotp', 'fedapt',
    'fedclip', 'facmic', 'clipadapter',
    'fedavglora', 'fedsalora', 'ffalora',
    'lppp', 'bitfit', 'lastkblocks'
]

METHOD_NAMES = {
    'zeroshot': 'Zero-shot CLIP',
    'fedavg_fullft': 'FedAvg+Full-FT',
    'promptfl': 'PromptFL',
    'fedotp': 'FedOTP',
    'fedapt': 'FedAPT',
    'fedclip': 'FedCLIP',
    'facmic': 'FACMIC',
    'clipadapter': 'CLIP-Adapter',
    'fedavglora': 'FedAvg-LoRA',
    'fedsalora': 'FedSA-LoRA',
    'ffalora': 'FFA-LoRA',
    'lppp': 'LP++',
    'bitfit': 'BitFit',
    'lastkblocks': 'Last-K Blocks',
}

def parse_checkpoint(ckpt_path):
    """Parse metrics from checkpoint filename or file."""
    import torch
    try:
        ckpt = torch.load(ckpt_path, weights_only=False)
        return {
            'A_G': ckpt.get('A_G', None),
            'A_P': ckpt.get('A_P', None),
            'A_U': ckpt.get('A_U', None),
            'O_bar': ckpt.get('O_bar', None),
        }
    except:
        return None

def parse_log_for_metrics(log_path):
    """Parse metrics from log file."""
    if not os.path.exists(log_path):
        return None

    try:
        with open(log_path, 'r') as f:
            content = f.read()

        # Look for the most recent metrics
        ag_matches = re.findall(r'A_G.*?:\s*([\d.]+)', content)
        ap_matches = re.findall(r'A_P.*?:\s*([\d.]+)', content)
        au_matches = re.findall(r'A_U.*?:\s*([\d.]+)', content)
        o_matches = re.findall(r'O.*?:\s*([\d.]+)', content)

        if ag_matches:
            return {
                'A_G': float(ag_matches[-1]) if ag_matches else None,
                'A_P': float(ap_matches[-1]) if ap_matches else None,
                'A_U': float(au_matches[-1]) if au_matches else None,
                'O_bar': float(o_matches[-1]) if o_matches else None,
            }
    except:
        pass

    return None

def parse_final_results(result_path):
    """Parse final averaged results."""
    if not os.path.exists(result_path):
        return None

    try:
        with open(result_path, 'r') as f:
            content = f.read()

        metrics = {}
        ag_match = re.search(r'A_G \(Global\):\s+([\d.]+)\s+±\s+([\d.]+)', content)
        ap_match = re.search(r'A_P \(Personalized\):\s+([\d.]+)\s+±\s+([\d.]+)', content)
        au_match = re.search(r'A_U \(Unseen\):\s+([\d.]+)\s+±\s+([\d.]+)', content)
        o_match = re.search(r'O \(Overall\):\s+([\d.]+)\s+±\s+([\d.]+)', content)

        if ag_match:
            metrics['A_G'] = (float(ag_match.group(1)), float(ag_match.group(2)))
        if ap_match:
            metrics['A_P'] = (float(ap_match.group(1)), float(ap_match.group(2)))
        if au_match:
            metrics['A_U'] = (float(au_match.group(1)), float(au_match.group(2)))
        if o_match:
            metrics['O'] = (float(o_match.group(1)), float(o_match.group(2)))

        return metrics if metrics else None
    except:
        return None

def check_progress(save_path='./cks_isic/', log_dir='./logs_isic/', seed=0):
    """Check progress of all experiments."""

    progress = {}

    for method in METHODS:
        progress[method] = {
            'runs': {},
            'final': None,
            'completed_runs': 0,
            'total_runs': 6,
        }

        # Check individual runs (unseen 0-5)
        for unseen in range(6):
            ckpt_pattern = f'{save_path}{method}_*_unseen{unseen}_seed{seed}.pth'
            ckpt_files = glob.glob(ckpt_pattern)

            if ckpt_files:
                metrics = parse_checkpoint(ckpt_files[0])
                if metrics and metrics.get('A_G') is not None:
                    progress[method]['runs'][unseen] = metrics
                    progress[method]['completed_runs'] += 1

        # Check final results
        final_pattern = f'{save_path}{method}_*_final_results_seed{seed}.txt'
        final_files = glob.glob(final_pattern)

        if final_files:
            final_metrics = parse_final_results(final_files[0])
            if final_metrics:
                progress[method]['final'] = final_metrics

    return progress

def print_progress(progress, clear_screen=True):
    """Print progress in a nice format."""

    if clear_screen:
        os.system('clear' if os.name != 'nt' else 'cls')

    print("=" * 120)
    print(f"Fed-ISIC2019 Benchmark Progress Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 120)
    print()

    # Overall progress
    total_runs = len(METHODS) * 6
    completed_runs = sum(p['completed_runs'] for p in progress.values())
    completed_methods = sum(1 for p in progress.values() if p['final'] is not None)

    print(f"Overall Progress: {completed_runs}/{total_runs} runs ({completed_runs/total_runs*100:.1f}%)")
    print(f"Completed Methods: {completed_methods}/{len(METHODS)} ({completed_methods/len(METHODS)*100:.1f}%)")
    print()

    # Progress bar
    bar_length = 50
    filled = int(bar_length * completed_runs / total_runs)
    bar = '█' * filled + '░' * (bar_length - filled)
    print(f"[{bar}] {completed_runs}/{total_runs}")
    print()

    print("=" * 120)
    print(f"{'Method':<20} {'Progress':<15} {'A_G':<12} {'A_P':<12} {'A_U':<12} {'O':<12} {'Status':<15}")
    print("-" * 120)

    for method in METHODS:
        p = progress[method]
        method_name = METHOD_NAMES.get(method, method)

        # Progress
        progress_str = f"{p['completed_runs']}/6"

        # Metrics
        if p['final']:
            ag_str = f"{p['final']['A_G'][0]:.4f}±{p['final']['A_G'][1]:.4f}" if 'A_G' in p['final'] else "N/A"
            ap_str = f"{p['final']['A_P'][0]:.4f}±{p['final']['A_P'][1]:.4f}" if 'A_P' in p['final'] else "N/A"
            au_str = f"{p['final']['A_U'][0]:.4f}±{p['final']['A_U'][1]:.4f}" if 'A_U' in p['final'] else "N/A"
            o_str = f"{p['final']['O'][0]:.4f}±{p['final']['O'][1]:.4f}" if 'O' in p['final'] else "N/A"
            status = "✓ COMPLETED"
        else:
            ag_str = ap_str = au_str = o_str = "-"
            if p['completed_runs'] > 0:
                status = "⏳ RUNNING"
            else:
                status = "⏸ PENDING"

        print(f"{method_name:<20} {progress_str:<15} {ag_str:<12} {ap_str:<12} {au_str:<12} {o_str:<12} {status:<15}")

        # Show individual run details if not completed
        if p['completed_runs'] > 0 and not p['final']:
            for unseen in sorted(p['runs'].keys()):
                metrics = p['runs'][unseen]
                ag = f"{metrics['A_G']:.4f}" if metrics.get('A_G') else "N/A"
                ap = f"{metrics['A_P']:.4f}" if metrics.get('A_P') else "N/A"
                au = f"{metrics['A_U']:.4f}" if metrics.get('A_U') else "N/A"
                o = f"{metrics['O_bar']:.4f}" if metrics.get('O_bar') else "N/A"
                print(f"  └─ Unseen {unseen}:    {'':<15} {ag:<12} {ap:<12} {au:<12} {o:<12}")

    print("=" * 120)
    print()
    print("Legend: ✓ COMPLETED | ⏳ RUNNING | ⏸ PENDING")
    print()
    print("Press Ctrl+C to exit")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Monitor Fed-ISIC2019 Benchmark Progress')
    parser.add_argument('--save_path', type=str, default='./cks_isic/', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs_isic/', help='Log directory')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--interval', type=int, default=10, help='Update interval in seconds')
    parser.add_argument('--once', action='store_true', help='Run once and exit')

    args = parser.parse_args()

    try:
        while True:
            progress = check_progress(args.save_path, args.log_dir, args.seed)
            print_progress(progress, clear_screen=not args.once)

            if args.once:
                break

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")

if __name__ == '__main__':
    main()
