#!/usr/bin/env python3
"""
Collect and summarize Fed-ISIC2019 Leave-One-Out benchmark results.
Usage: python3 collect_isic_results.py
"""

import argparse
import glob
import os
import re

# Define all methods in order
METHODS = [
    ('zeroshot', 'Zero-shot CLIP'),
    ('fedavg_fullft', 'FedAvg+Full-FT'),
    ('promptfl', 'PromptFL'),
    ('fedotp', 'FedOTP'),
    ('fedapt', 'FedAPT'),
    ('fedclip', 'FedCLIP'),
    ('facmic', 'FACMIC'),
    ('clipadapter', 'CLIP-Adapter'),
    ('fedavglora', 'FedAvg-LoRA'),
    ('fedsalora', 'FedSA-LoRA'),
    ('ffalora', 'FFA-LoRA'),
    ('lppp', 'LP++'),
    ('bitfit', 'BitFit'),
    ('lastkblocks', 'Last-K Blocks'),
]

def parse_result_file(filepath):
    """Parse a final_results file and extract metrics."""
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r') as f:
        content = f.read()

    # Accept legacy labeled rows such as ``A_G (Global): value ± std``
    # and the current generic rows such as ``A_G value ± std``.
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)'
    row_pattern = re.compile(
        rf'^\s*(A_G|A_P|A_U|O(?:_bar)?)\s*'
        rf'(?:\([^\n)]*\))?\s*:?\s+({number})\s*±\s*({number})\s*$',
        re.MULTILINE,
    )
    metrics = {}
    for match in row_pattern.finditer(content):
        name = 'O' if match.group(1) in {'O', 'O_bar'} else match.group(1)
        metrics[name] = (float(match.group(2)), float(match.group(3)))

    return metrics if metrics else None


def find_result_file(save_path, method_tag, seed=0):
    """Find the final_results file for a given method."""
    # Pattern: <method>_*_final_results_seed{seed}.txt
    pattern = os.path.join(save_path, f'{method_tag}_*_final_results_seed{seed}.txt')
    files = glob.glob(pattern)

    if files:
        return files[0]

    # Try without wildcard
    pattern2 = os.path.join(save_path, f'{method_tag}_final_results_seed{seed}.txt')
    if os.path.exists(pattern2):
        return pattern2

    return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Collect Fed-ISIC2019 leave-one-out benchmark results.')
    parser.add_argument(
        '--save-path', default='./CLIP_v3/ISIC/',
        help='directory containing final result files (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    save_path = args.save_path
    seed = args.seed

    print("=" * 100)
    print("Fed-ISIC2019 Benchmark Results Summary")
    print("=" * 100)
    print(f"Save path: {save_path}")
    print(f"Seed: {seed}")
    print("=" * 100)
    print()

    # Collect results
    results = {}
    for method_tag, method_name in METHODS:
        result_file = find_result_file(save_path, method_tag, seed)

        if result_file:
            metrics = parse_result_file(result_file)
            if metrics:
                results[method_tag] = (method_name, metrics)
                print(f"✓ Found results for {method_name}: {result_file}")
            else:
                print(f"✗ Failed to parse {method_name}: {result_file}")
        else:
            print(f"✗ No results found for {method_name}")

    print()
    print("=" * 100)
    print("Results Table")
    print("=" * 100)
    print()

    # Print table header
    print(f"{'Method':<20} {'A_G (Global)':<20} {'A_P (Personal)':<20} {'A_U (Unseen)':<20} {'O (Overall)':<20}")
    print("-" * 100)

    # Print results
    for method_tag, method_name in METHODS:
        if method_tag in results:
            _, metrics = results[method_tag]

            ag_str = f"{metrics['A_G'][0]:.4f} ± {metrics['A_G'][1]:.4f}" if 'A_G' in metrics else "N/A"
            ap_str = f"{metrics['A_P'][0]:.4f} ± {metrics['A_P'][1]:.4f}" if 'A_P' in metrics else "N/A"
            au_str = f"{metrics['A_U'][0]:.4f} ± {metrics['A_U'][1]:.4f}" if 'A_U' in metrics else "N/A"
            o_str = f"{metrics['O'][0]:.4f} ± {metrics['O'][1]:.4f}" if 'O' in metrics else "N/A"

            print(f"{method_name:<20} {ag_str:<20} {ap_str:<20} {au_str:<20} {o_str:<20}")
        else:
            print(f"{method_name:<20} {'N/A':<20} {'N/A':<20} {'N/A':<20} {'N/A':<20}")

    print()
    print("=" * 100)

    # Generate markdown table
    md_file = './results_isic_summary.md'
    with open(md_file, 'w') as f:
        f.write("# Fed-ISIC2019 Benchmark Results\n\n")
        f.write("## Experimental Setup\n\n")
        f.write("- **Dataset**: Fed-ISIC2019 (6 clients)\n")
        f.write("- **Evaluation**: Leave-One-Out (6 runs per method)\n")
        f.write("- **Data Split**: 70% train, 10% val, 20% test\n")
        f.write("- **Model**: BiomedCLIP (ViT-B/16)\n")
        f.write("- **Seed**: {}\n\n".format(seed))

        f.write("## Metrics\n\n")
        f.write("- **A_G (Global)**: Global model on trained clients' test sets\n")
        f.write("- **A_P (Personalized)**: Local models on local test sets\n")
        f.write("- **A_U (Unseen)**: Global model on unseen client's all data\n")
        f.write("- **O (Overall)**: (A_G + A_P + A_U) / 3\n\n")

        f.write("## Results\n\n")
        f.write("| Method | A_G (Global) | A_P (Personalized) | A_U (Unseen) | O (Overall) |\n")
        f.write("|--------|--------------|-------------------|--------------|-------------|\n")

        for method_tag, method_name in METHODS:
            if method_tag in results:
                _, metrics = results[method_tag]

                ag_str = f"{metrics['A_G'][0]:.4f} ± {metrics['A_G'][1]:.4f}" if 'A_G' in metrics else "N/A"
                ap_str = f"{metrics['A_P'][0]:.4f} ± {metrics['A_P'][1]:.4f}" if 'A_P' in metrics else "N/A"
                au_str = f"{metrics['A_U'][0]:.4f} ± {metrics['A_U'][1]:.4f}" if 'A_U' in metrics else "N/A"
                o_str = f"{metrics['O'][0]:.4f} ± {metrics['O'][1]:.4f}" if 'O' in metrics else "N/A"

                f.write(f"| {method_name} | {ag_str} | {ap_str} | {au_str} | {o_str} |\n")
            else:
                f.write(f"| {method_name} | N/A | N/A | N/A | N/A |\n")

    print(f"Markdown table saved to: {md_file}")
    print()


if __name__ == '__main__':
    main()
