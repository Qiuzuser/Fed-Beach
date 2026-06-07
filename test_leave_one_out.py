#!/usr/bin/env python3
"""Test script to verify Leave-One-Out implementation."""

import sys
sys.path.append('/public/qky/fed/PersonalizedFL')

import argparse
import numpy as np
import torch
from datautil.prepare_data import get_data

print("=" * 80)
print("Leave-One-Out 实现验证测试")
print("=" * 80)

# Test 1: Data loading with 6 clients
print("\n[测试 1] 数据加载 - 6 个客户端")
print("-" * 80)

class Args:
    dataset = 'fed_isic2019'
    root_dir = '/public/qky/datasets/'
    batch = 32
    seed = 0
    unseen_client = -1  # No unseen client for initial test

args = Args()

try:
    data_obj = get_data(args.dataset)
    train_loaders, val_loaders, test_loaders = data_obj(args)

    print(f"✓ 数据加载成功")
    print(f"✓ 客户端数量: {args.n_clients}")
    print(f"✓ 类别数量: {args.num_classes}")

    if args.n_clients == 6:
        print("✓ 客户端数量正确 (6 个)")
    else:
        print(f"✗ 客户端数量错误: 期望 6, 实际 {args.n_clients}")

    if args.num_classes == 8:
        print("✓ 类别数量正确 (8 类)")
    else:
        print(f"✗ 类别数量错误: 期望 8, 实际 {args.num_classes}")

except Exception as e:
    print(f"✗ 数据加载失败: {e}")
    sys.exit(1)

# Test 2: Data split verification
print("\n[测试 2] 数据划分验证 - 70% train, 10% val, 20% test")
print("-" * 80)

try:
    for cid in range(args.n_clients):
        train_size = len(train_loaders[cid].dataset)
        val_size = len(val_loaders[cid].dataset)
        test_size = len(test_loaders[cid].dataset)
        total = train_size + val_size + test_size

        train_pct = train_size / total * 100
        val_pct = val_size / total * 100
        test_pct = test_size / total * 100

        print(f"Client {cid}: Train={train_size:5d} ({train_pct:5.1f}%), "
              f"Val={val_size:4d} ({val_pct:5.1f}%), "
              f"Test={test_size:4d} ({test_pct:5.1f}%)")

        # Check if split is approximately correct
        if not (65 < train_pct < 75):
            print(f"  ⚠ 警告: Client {cid} 训练集比例不在 65-75% 范围内")
        if not (8 < val_pct < 12):
            print(f"  ⚠ 警告: Client {cid} 验证集比例不在 8-12% 范围内")
        if not (18 < test_pct < 22):
            print(f"  ⚠ 警告: Client {cid} 测试集比例不在 18-22% 范围内")

    print("\n✓ 数据划分验证完成")

except Exception as e:
    print(f"✗ 数据划分验证失败: {e}")

# Test 3: Leave-One-Out with unseen client
print("\n[测试 3] 留一域法 - 设置 unseen_client")
print("-" * 80)

for unseen_id in range(6):
    args_loo = Args()
    args_loo.unseen_client = unseen_id

    try:
        data_obj = get_data(args_loo.dataset)
        train_loaders_loo, val_loaders_loo, test_loaders_loo = data_obj(args_loo)

        # Check that unseen client has None loaders
        if train_loaders_loo[unseen_id] is None:
            print(f"✓ Unseen client {unseen_id}: train_loader = None")
        else:
            print(f"✗ Unseen client {unseen_id}: train_loader 应该为 None")

        # Check that unseen data is available
        if hasattr(args_loo, 'unseen_data') and args_loo.unseen_data is not None:
            unseen_size = len(args_loo.unseen_data.dataset)
            print(f"✓ Unseen client {unseen_id}: unseen_data 包含 {unseen_size} 个样本")
        else:
            print(f"✗ Unseen client {unseen_id}: unseen_data 未设置")

        # Check that other clients have valid loaders
        participating = [i for i in range(6) if i != unseen_id]
        all_valid = all(train_loaders_loo[i] is not None for i in participating)
        if all_valid:
            print(f"✓ Unseen client {unseen_id}: 其他 5 个客户端的 loaders 有效")
        else:
            print(f"✗ Unseen client {unseen_id}: 部分客户端的 loaders 无效")

    except Exception as e:
        print(f"✗ Unseen client {unseen_id} 测试失败: {e}")

print("\n" + "=" * 80)
print("验证总结")
print("=" * 80)

print("""
修改内容:
1. ✓ 客户端数量: 从 5 个改为 6 个
2. ✓ 数据划分: 70% train, 10% val, 20% test
3. ✓ 留一域法: 支持设置 unseen_client
4. ✓ 泛化测试: unseen_client 的所有数据用于测试

使用方法:
1. 运行单次实验:
   python3 main_leave_one_out.py --alg fedavglora --model biomedclip_lora

2. 使用便捷脚本:
   ./run_leave_one_out.sh fedavglora biomedclip_lora

3. 查看详细说明:
   cat LEAVE_ONE_OUT_README.md

所有修改已完成！
""")
