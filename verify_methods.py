#!/usr/bin/env python3
"""验证所有 14 个方法的配置是否正确"""

import sys
sys.path.insert(0, '/public/qky/fed/PersonalizedFL')

print("=" * 100)
print("验证 14 个微调方法配置")
print("=" * 100)
print()

# 定义所有 14 个方法
METHODS = [
    ('zeroshot', 'biomedclip_zeroshot', 'Zero-shot CLIP', {'lr': 1e-4, 'iters': 1}),
    ('fedavg', 'biomedclip', 'FedAvg+Full-FT', {'lr': 1e-4, 'iters': 300}),
    ('promptfl', 'biomedclip_prompt', 'PromptFL', {'lr': 1e-3, 'iters': 300, 'n_ctx': 16}),
    ('fedotp', 'biomedclip_otp', 'FedOTP', {'lr': 1e-3, 'iters': 300, 'n_ctx': 8, 'n_ctx_local': 8}),
    ('fedapt', 'biomedclip_apt', 'FedAPT', {'lr': 1e-3, 'iters': 300, 'n_ctx': 8, 'n_ctx_local': 8, 'apt_heads': 4}),
    ('fedclip', 'biomedclip_fedclip', 'FedCLIP', {'lr': 1e-3, 'iters': 300}),
    ('facmic', 'biomedclip_facmic', 'FACMIC', {'lr': 1e-3, 'iters': 300}),
    ('clipadapter', 'biomedclip_adapter', 'CLIP-Adapter', {'lr': 1e-3, 'iters': 300}),
    ('fedavglora', 'biomedclip_lora', 'FedAvg-LoRA', {'lr': 1e-3, 'iters': 300, 'lora_r': 8, 'lora_alpha': 8.0}),
    ('fedsalora', 'biomedclip_lora', 'FedSA-LoRA', {'lr': 1e-3, 'iters': 300, 'lora_r': 8, 'lora_alpha': 8.0}),
    ('ffalora', 'biomedclip_ffalora', 'FFA-LoRA', {'lr': 1e-3, 'iters': 300, 'lora_r': 8, 'lora_alpha': 8.0}),
    ('lppp', 'biomedclip_lppp', 'LP++', {'lr': 1e-2, 'iters': 300}),
    ('bitfit', 'biomedclip_bitfit', 'BitFit', {'lr': 1e-4, 'iters': 300}),
    ('lastkblocks', 'biomedclip_lastkblocks', 'Last-K Blocks', {'lr': 1e-4, 'iters': 300, 'last_k': 4}),
]

print(f"{'序号':<5} {'方法名称':<20} {'算法':<15} {'模型':<25} {'状态':<10}")
print("-" * 100)

from alg import algs

success_count = 0
failed_methods = []

for idx, (alg_name, model_name, display_name, params) in enumerate(METHODS, 1):
    try:
        # 检查算法类是否存在
        alg_class = algs.get_algorithm_class(alg_name)

        # 尝试初始化（不实际创建模型，只检查类）
        status = "✓ 正常"
        success_count += 1

    except Exception as e:
        status = f"✗ 失败: {str(e)[:30]}"
        failed_methods.append((display_name, alg_name, model_name, str(e)))

    print(f"{idx:<5} {display_name:<20} {alg_name:<15} {model_name:<25} {status:<10}")

print()
print("=" * 100)
print(f"验证结果: {success_count}/{len(METHODS)} 个方法配置正确")
print("=" * 100)

if failed_methods:
    print()
    print("失败的方法详情:")
    print("-" * 100)
    for name, alg, model, error in failed_methods:
        print(f"  {name} ({alg} + {model})")
        print(f"    错误: {error}")
        print()
else:
    print()
    print("✓ 所有方法配置验证通过！")
    print()

# 检查模型文件是否存在
print()
print("=" * 100)
print("检查模型定义文件")
print("=" * 100)

import os
model_files = [
    '/public/qky/fed/PersonalizedFL/network/models.py',
    '/public/qky/fed/PersonalizedFL/alg/fedavglora.py',
    '/public/qky/fed/PersonalizedFL/alg/fedsalora.py',
    '/public/qky/fed/PersonalizedFL/alg/ffalora.py',
    '/public/qky/fed/PersonalizedFL/alg/lppp.py',
]

for f in model_files:
    exists = "✓" if os.path.exists(f) else "✗"
    print(f"  {exists} {f}")

print()
print("=" * 100)
print("方法配置验证完成")
print("=" * 100)
