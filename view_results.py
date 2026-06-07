#!/usr/bin/env python3
"""
手动查看和生成当前已完成实验的结果表格
可以在实验进行中随时运行，查看已完成的结果
"""

import os
import re
import glob
import argparse
from datetime import datetime

# 定义所有方法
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


def parse_single_result(filepath):
    """解析单次实验结果文件"""
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r') as f:
        content = f.read()

    metrics = {}
    ag_match = re.search(r'A_G \(Global\):\s+([\d.]+)', content)
    ap_match = re.search(r'A_P \(Personalized\):\s+([\d.]+)', content)
    au_match = re.search(r'A_U \(Unseen\):\s+([\d.]+)', content)
    o_match = re.search(r'O \(Overall\):\s+([\d.]+)', content)

    if ag_match:
        metrics['A_G'] = float(ag_match.group(1))
    if ap_match:
        metrics['A_P'] = float(ap_match.group(1))
    if au_match:
        metrics['A_U'] = float(au_match.group(1))
    if o_match:
        metrics['O'] = float(o_match.group(1))

    return metrics if metrics else None


def parse_final_result(filepath):
    """解析最终平均结果文件"""
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r') as f:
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


def collect_results(save_path='./cks_isic/', seed=0):
    """收集所有已完成的结果"""
    results = {}

    for method_tag, method_name in METHODS:
        results[method_tag] = {
            'name': method_name,
            'runs': {},
            'final': None,
            'completed_runs': 0,
        }

        # 检查单次实验结果
        for unseen in range(6):
            result_pattern = f'{save_path}{method_tag}_*_unseen{unseen}_seed{seed}_result.txt'
            result_files = glob.glob(result_pattern)

            if result_files:
                metrics = parse_single_result(result_files[0])
                if metrics:
                    results[method_tag]['runs'][unseen] = metrics
                    results[method_tag]['completed_runs'] += 1

        # 检查最终平均结果
        final_pattern = f'{save_path}{method_tag}_*_final_results_seed{seed}.txt'
        final_files = glob.glob(final_pattern)

        if final_files:
            final_metrics = parse_final_result(final_files[0])
            if final_metrics:
                results[method_tag]['final'] = final_metrics

    return results


def print_table(results, output_file=None):
    """打印结果表格"""
    lines = []

    lines.append("=" * 120)
    lines.append(f"Fed-ISIC2019 Benchmark Results - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 120)
    lines.append("")

    # 统计
    total_methods = len(METHODS)
    completed_methods = sum(1 for r in results.values() if r['final'] is not None)
    total_runs = total_methods * 6
    completed_runs = sum(r['completed_runs'] for r in results.values())

    lines.append(f"Progress: {completed_runs}/{total_runs} runs ({completed_runs/total_runs*100:.1f}%)")
    lines.append(f"Completed Methods: {completed_methods}/{total_methods} ({completed_methods/total_methods*100:.1f}%)")
    lines.append("")

    # 表格
    lines.append("=" * 120)
    lines.append(f"{'Method':<20} {'Progress':<12} {'A_G':<18} {'A_P':<18} {'A_U':<18} {'O':<18} {'Status':<10}")
    lines.append("-" * 120)

    for method_tag, method_name in METHODS:
        r = results[method_tag]

        progress = f"{r['completed_runs']}/6"

        if r['final']:
            # 已完成所有 6 次实验
            ag_str = f"{r['final']['A_G'][0]:.4f}±{r['final']['A_G'][1]:.4f}" if 'A_G' in r['final'] else "N/A"
            ap_str = f"{r['final']['A_P'][0]:.4f}±{r['final']['A_P'][1]:.4f}" if 'A_P' in r['final'] else "N/A"
            au_str = f"{r['final']['A_U'][0]:.4f}±{r['final']['A_U'][1]:.4f}" if 'A_U' in r['final'] else "N/A"
            o_str = f"{r['final']['O'][0]:.4f}±{r['final']['O'][1]:.4f}" if 'O' in r['final'] else "N/A"
            status = "✓ DONE"
        elif r['completed_runs'] > 0:
            # 部分完成，显示当前平均值
            import numpy as np
            ag_vals = [m['A_G'] for m in r['runs'].values() if 'A_G' in m]
            ap_vals = [m['A_P'] for m in r['runs'].values() if 'A_P' in m]
            au_vals = [m['A_U'] for m in r['runs'].values() if 'A_U' in m]
            o_vals = [m['O'] for m in r['runs'].values() if 'O' in m]

            ag_str = f"{np.mean(ag_vals):.4f} ({len(ag_vals)})" if ag_vals else "N/A"
            ap_str = f"{np.mean(ap_vals):.4f} ({len(ap_vals)})" if ap_vals else "N/A"
            au_str = f"{np.mean(au_vals):.4f} ({len(au_vals)})" if au_vals else "N/A"
            o_str = f"{np.mean(o_vals):.4f} ({len(o_vals)})" if o_vals else "N/A"
            status = "⏳ RUNNING"
        else:
            ag_str = ap_str = au_str = o_str = "-"
            status = "⏸ PENDING"

        lines.append(f"{method_name:<20} {progress:<12} {ag_str:<18} {ap_str:<18} {au_str:<18} {o_str:<18} {status:<10}")

        # 显示单次实验详情（如果未完成）
        if r['completed_runs'] > 0 and not r['final']:
            for unseen in sorted(r['runs'].keys()):
                m = r['runs'][unseen]
                ag = f"{m['A_G']:.4f}" if 'A_G' in m else "N/A"
                ap = f"{m['A_P']:.4f}" if 'A_P' in m else "N/A"
                au = f"{m['A_U']:.4f}" if 'A_U' in m else "N/A"
                o = f"{m['O']:.4f}" if 'O' in m else "N/A"
                lines.append(f"  └─ Unseen {unseen}  {'':<12} {ag:<18} {ap:<18} {au:<18} {o:<18}")

    lines.append("=" * 120)
    lines.append("")
    lines.append("Legend:")
    lines.append("  ✓ DONE    - All 6 runs completed, showing mean ± std")
    lines.append("  ⏳ RUNNING - Partial runs completed, showing current mean (n)")
    lines.append("  ⏸ PENDING - Not started yet")
    lines.append("=" * 120)

    # 打印到终端
    for line in lines:
        print(line)

    # 保存到文件
    if output_file:
        with open(output_file, 'w') as f:
            f.write('\n'.join(lines))
        print(f"\nResults saved to: {output_file}")


def generate_markdown(results, output_file='results_current.md'):
    """生成 Markdown 格式的表格"""
    lines = []

    lines.append("# Fed-ISIC2019 Benchmark Results (Current)")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 统计
    total_methods = len(METHODS)
    completed_methods = sum(1 for r in results.values() if r['final'] is not None)
    total_runs = total_methods * 6
    completed_runs = sum(r['completed_runs'] for r in results.values())

    lines.append("## Progress")
    lines.append("")
    lines.append(f"- **Runs**: {completed_runs}/{total_runs} ({completed_runs/total_runs*100:.1f}%)")
    lines.append(f"- **Methods**: {completed_methods}/{total_methods} ({completed_methods/total_methods*100:.1f}%)")
    lines.append("")

    lines.append("## Results")
    lines.append("")
    lines.append("| Method | Progress | A_G (Global) | A_P (Personalized) | A_U (Unseen) | O (Overall) | Status |")
    lines.append("|--------|----------|--------------|-------------------|--------------|-------------|--------|")

    for method_tag, method_name in METHODS:
        r = results[method_tag]

        progress = f"{r['completed_runs']}/6"

        if r['final']:
            ag_str = f"{r['final']['A_G'][0]:.4f}±{r['final']['A_G'][1]:.4f}" if 'A_G' in r['final'] else "N/A"
            ap_str = f"{r['final']['A_P'][0]:.4f}±{r['final']['A_P'][1]:.4f}" if 'A_P' in r['final'] else "N/A"
            au_str = f"{r['final']['A_U'][0]:.4f}±{r['final']['A_U'][1]:.4f}" if 'A_U' in r['final'] else "N/A"
            o_str = f"{r['final']['O'][0]:.4f}±{r['final']['O'][1]:.4f}" if 'O' in r['final'] else "N/A"
            status = "✓ DONE"
        elif r['completed_runs'] > 0:
            import numpy as np
            ag_vals = [m['A_G'] for m in r['runs'].values() if 'A_G' in m]
            ap_vals = [m['A_P'] for m in r['runs'].values() if 'A_P' in m]
            au_vals = [m['A_U'] for m in r['runs'].values() if 'A_U' in m]
            o_vals = [m['O'] for m in r['runs'].values() if 'O' in m]

            ag_str = f"{np.mean(ag_vals):.4f}" if ag_vals else "N/A"
            ap_str = f"{np.mean(ap_vals):.4f}" if ap_vals else "N/A"
            au_str = f"{np.mean(au_vals):.4f}" if au_vals else "N/A"
            o_str = f"{np.mean(o_vals):.4f}" if o_vals else "N/A"
            status = "⏳ RUNNING"
        else:
            ag_str = ap_str = au_str = o_str = "-"
            status = "⏸ PENDING"

        lines.append(f"| {method_name} | {progress} | {ag_str} | {ap_str} | {au_str} | {o_str} | {status} |")

    lines.append("")
    lines.append("**Legend**:")
    lines.append("- ✓ DONE: All 6 runs completed")
    lines.append("- ⏳ RUNNING: Partial runs completed")
    lines.append("- ⏸ PENDING: Not started yet")

    with open(output_file, 'w') as f:
        f.write('\n'.join(lines))

    print(f"Markdown table saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='View current benchmark results')
    parser.add_argument('--save_path', type=str, default='./cks_isic/', help='Checkpoint directory')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--output', type=str, default=None, help='Save text output to file')
    parser.add_argument('--markdown', type=str, default='results_current.md', help='Markdown output file')

    args = parser.parse_args()

    print("Collecting results...")
    results = collect_results(args.save_path, args.seed)

    print()
    print_table(results, args.output)

    print()
    generate_markdown(results, args.markdown)


if __name__ == '__main__':
    main()
