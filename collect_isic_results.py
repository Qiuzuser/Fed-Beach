#!/usr/bin/env python3
"""
Collect and summarize Fed-ISIC2019 Leave-One-Out benchmark results.
Usage: python3 collect_isic_results.py
"""

import os
import re
import glob
from collections import defaultdict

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

    # Extract metrics using regex
    metrics = {}

    # Pattern: A_G (Global):        0.7204 ± 0.0038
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


def main():
    save_path = './cks_isic/'
    seed = 0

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
