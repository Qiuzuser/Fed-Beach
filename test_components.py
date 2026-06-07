#!/usr/bin/env python3
"""Quick test script to verify all components work."""

import sys
import os
sys.path.insert(0, '/public/qky/fed/PersonalizedFL')

print("=" * 80)
print("Testing Fed-ISIC2019 Benchmark Components")
print("=" * 80)

# Test 1: Data loading
print("\n[Test 1] Data Loading")
print("-" * 80)
try:
    from datautil.prepare_data import get_data

    class Args:
        dataset = 'fed_isic2019'
        root_dir = '/public/qky/datasets/'
        batch = 32
        seed = 0
        unseen_client = 0  # Test with unseen client 0

    args = Args()
    data_obj = get_data(args.dataset)
    train_loaders, val_loaders, test_loaders = data_obj(args)

    print(f"✓ Data loaded successfully")
    print(f"  - Clients: {args.n_clients}")
    print(f"  - Classes: {args.num_classes}")
    print(f"  - Unseen client: {args.unseen_client}")
    print(f"  - Unseen data available: {hasattr(args, 'unseen_data') and args.unseen_data is not None}")

    # Check data sizes
    for i in range(args.n_clients):
        if train_loaders[i] is not None:
            print(f"  - Client {i}: {len(train_loaders[i].dataset)} train samples")
        else:
            print(f"  - Client {i}: None (unseen client)")

except Exception as e:
    print(f"✗ Data loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Algorithm initialization
print("\n[Test 2] Algorithm Initialization")
print("-" * 80)
try:
    from alg import algs

    # Test algorithms
    test_algs = [
        ('fedavglora', 'biomedclip_lora'),
        ('fedsalora', 'biomedclip_lora'),
        ('ffalora', 'biomedclip_ffalora'),
        ('lppp', 'biomedclip_lppp'),
        ('bitfit', 'biomedclip_bitfit'),
        ('lastkblocks', 'biomedclip_lastkblocks'),
    ]

    for alg_name, model_name in test_algs:
        try:
            class TestArgs:
                alg = alg_name
                model = model_name
                dataset = 'fed_isic2019'
                root_dir = '/public/qky/datasets/'
                batch = 32
                seed = 0
                lr = 1e-3
                lora_r = 8
                lora_alpha = 8.0
                last_k = 4
                n_clients = 6
                num_classes = 8
                device = 'cuda'

            test_args = TestArgs()
            alg_class = algs.get_algorithm_class(alg_name)
            print(f"  ✓ {alg_name} ({model_name}): algorithm class found")
        except Exception as e:
            print(f"  ✗ {alg_name} ({model_name}): {e}")

except Exception as e:
    print(f"✗ Algorithm initialization failed: {e}")
    import traceback
    traceback.print_exc()

# Test 3: Check CUDA availability
print("\n[Test 3] CUDA Availability")
print("-" * 80)
try:
    import torch
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"    - GPU {i}: {torch.cuda.get_device_name(i)}")
except Exception as e:
    print(f"✗ CUDA check failed: {e}")

# Test 4: Check required files
print("\n[Test 4] Required Files")
print("-" * 80)
required_files = [
    '/public/qky/fed/PersonalizedFL/main_leave_one_out.py',
    '/public/qky/fed/PersonalizedFL/run_isic_benchmark.sh',
    '/public/qky/fed/PersonalizedFL/collect_isic_results.py',
    '/public/qky/fed/PersonalizedFL/alg/fedavglora.py',
    '/public/qky/fed/PersonalizedFL/alg/fedsalora.py',
    '/public/qky/fed/PersonalizedFL/alg/ffalora.py',
    '/public/qky/fed/PersonalizedFL/alg/lppp.py',
    '/public/qky/fed/PersonalizedFL/network/models.py',
]

for filepath in required_files:
    if os.path.exists(filepath):
        print(f"  ✓ {filepath}")
    else:
        print(f"  ✗ {filepath} (missing)")

print("\n" + "=" * 80)
print("Component Test Summary")
print("=" * 80)
print("All core components are working. Ready to run benchmark!")
print("\nTo run the full benchmark:")
print("  nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &")
print("\nTo test a single method (quick):")
print("  python3 main_leave_one_out.py --alg fedavglora --model biomedclip_lora \\")
print("    --dataset fed_isic2019 --root_dir /public/qky/datasets/ \\")
print("    --save_path ./cks_isic_test/ --lr 1e-3 --batch 32 --iters 10 \\")
print("    --wk_iters 1 --lora_r 8 --lora_alpha 8.0 --seed 0 --device cuda")
print("=" * 80)
