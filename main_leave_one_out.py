#!/usr/bin/env python3
"""
Leave-One-Out training script for Fed-ISIC2019 with 6 clients.

This script runs 6 experiments, each time leaving one client out as the unseen client.
Final metrics (A_G, A_P, A_U, O) are averaged over all 6 runs.
"""

import argparse
import os
import sys
import numpy as np
import torch
import copy

from alg import algs
from util.evalandprint import evalandprint, load_resume
from datautil.prepare_data import get_data, ISIC_LABEL_NAMES, GDR_LABEL_NAMES, CAMELYON_LABEL_NAMES, COVIDXR_GLOBAL_LABELS, COVIDXR_CLIENT_LABELS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', type=str, default='fedavglora',
                        help='Algorithm to choose: [fedavg | fedavglora | fedsalora | ffalora | lppp | bitfit | lastkblocks | ...]')
    parser.add_argument('--model', type=str, default='biomedclip_lora',
                        help='Model: [biomedclip_lora | biomedclip_ffalora | biomedclip_lppp | biomedclip_bitfit | biomedclip_lastkblocks | ...]')
    parser.add_argument('--dataset', type=str, default='fed_isic2019')
    parser.add_argument('--root_dir', type=str, default='/public/qky/datasets/')
    parser.add_argument('--save_path', type=str, default='./cks_isic/')

    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--iters', type=int, default=300, help='Total iterations')
    parser.add_argument('--wk_iters', type=int, default=1, help='Local iterations per round')

    # Model-specific parameters
    parser.add_argument('--lora_r', type=int, default=8, help='LoRA rank')
    parser.add_argument('--lora_alpha', type=float, default=8.0, help='LoRA alpha')
    parser.add_argument('--last_k', type=int, default=4, help='Last K blocks for fine-tuning')

    # Prompt-based method parameters
    parser.add_argument('--n_ctx', type=int, default=16, help='Number of context tokens for prompt')
    parser.add_argument('--n_ctx_local', type=int, default=8, help='Number of local context tokens')
    parser.add_argument('--ctx_init', type=str, default=None, help='Context initialization text')
    parser.add_argument('--lam_ot', type=float, default=0.1, help='OT lambda for FedOTP')
    parser.add_argument('--ot_eps', type=float, default=0.1, help='OT epsilon for FedOTP')
    parser.add_argument('--ot_iters', type=int, default=50, help='OT iterations for FedOTP')
    parser.add_argument('--apt_heads', type=int, default=4, help='Number of attention heads for FedAPT')

    # FedTPG parameters
    parser.add_argument('--d_ctx', type=int, default=1, help='FedTPG prompt depth (number of injected layers)')
    parser.add_argument('--prompt_depth', type=int, default=0, help='FedTPG PromptTranslator self-attention depth')

    # FedPGP parameters
    parser.add_argument('--bottleneck', type=int, default=4, help='FedPGP low-rank bottleneck dimension')
    parser.add_argument('--fedpgp_mu', type=float, default=1.0, help='FedPGP contrastive loss weight')
    parser.add_argument('--fedpgp_temp', type=float, default=0.5, help='FedPGP contrastive temperature')

    # FedSelect parameters
    parser.add_argument('--la_epochs', type=int, default=5, help='FedSelect local alternating SGD epochs per round')
    parser.add_argument('--prune_percent', type=float, default=25, help='FedSelect mask promotion fraction per update (0-100)')
    parser.add_argument('--prune_target', type=float, default=80, help='FedSelect max local param fraction allowed (0-100)')
    parser.add_argument('--lth_epoch_iters', type=int, default=3, help='FedSelect rounds between mask updates')

    # Surgical FT parameters
    parser.add_argument('--tune_option', type=str, default='last_n',
                        help='SurgicalFT blocks to unfreeze: all|first_n|last_n|head_only|norm_head|patch_embed')
    parser.add_argument('--n_blocks', type=int, default=4, help='SurgicalFT number of blocks to unfreeze (for first_n/last_n)')
    parser.add_argument('--auto_tune', type=str, default='none', help='SurgicalFT per-param LR strategy: none|RGN|eb')
    parser.add_argument('--n_auto_batches', type=int, default=5, help='SurgicalFT batches for auto-tune weight estimation')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay (used by SurgicalFT Adam)')
    parser.add_argument('--lr_mlp', type=float, default=1e-4, help='FedMedCLIP-Full: learning rate for private LocalMLP')

    # Other settings
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--unseen_client_id', type=int, default=-1,
                        help='If >=0, only run that single unseen client; '
                             'otherwise run the full 6-fold loop.')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from the last saved checkpoint '
                             '({save_path}/{alg}_..._unseen{N}_seed{S}_last.pth) if present.')
    parser.add_argument('--patience', type=int, default=0,
                        help='Early stopping: stop if no val-acc improvement '
                             'for this many evaluation rounds (each eval covers '
                             '10 training rounds). 0 disables.')

    args = parser.parse_args()
    return args


def run_single_experiment(args, unseen_client_id):
    """Run a single Leave-One-Out experiment with one client held out."""

    print("\n" + "=" * 80)
    print(f"Leave-One-Out Experiment: Unseen Client = {unseen_client_id}")
    print("=" * 80)

    # Set unseen client
    args.unseen_client = unseen_client_id

    # Load data
    print(f"\nLoading data with client {unseen_client_id} as unseen...")
    data_obj = get_data(args.dataset)
    train_loaders, val_loaders, test_loaders = data_obj(args)

    # Get participating clients (exclude unseen)
    trained_clients = [i for i in range(args.n_clients) if i != unseen_client_id]
    print(f"Participating clients: {trained_clients}")
    print(f"Unseen client: {unseen_client_id}")

    # Initialize algorithm
    print(f"\nInitializing algorithm: {args.alg}")
    algclass = algs.get_algorithm_class(args.alg)(args)

    # Training loop state
    best_acc = [0.0] * args.n_clients
    best_tacc = [0.0] * args.n_clients
    best_changed = False
    best_no_improve = 0
    best_val_mean = None
    start_iter = 0

    save_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_unseen{unseen_client_id}_seed{args.seed}.pth'
    )

    # Optional: resume from the last-saved checkpoint
    if getattr(args, 'resume', False):
        resumed = load_resume(algclass, save_path)
        if resumed is not None:
            start_iter = resumed['start_iter']
            if resumed.get('best_acc') is not None:
                best_acc = resumed['best_acc']
            if resumed.get('best_tacc') is not None:
                best_tacc = resumed['best_tacc']
            best_no_improve = resumed.get('best_no_improve', 0)
            best_val_mean = resumed.get('best_val_mean', None)
            print(f"[resume] continuing from round {start_iter} "
                  f"(best_val_mean={best_val_mean}, no_improve={best_no_improve})")
        else:
            print("[resume] no checkpoint found, starting from scratch")

    print(f"\nStarting training for {args.iters} iterations "
          f"(start={start_iter})...")
    for a_iter in range(start_iter, args.iters):
        print(f"\n--- Iteration {a_iter + 1}/{args.iters} ---")

        # Local training on participating clients only
        for client_idx in trained_clients:
            for _ in range(args.wk_iters):
                algclass.client_train(client_idx, train_loaders[client_idx], a_iter)

        # Server aggregation
        algclass.server_aggre()

        # Evaluation every 10 iterations
        if (a_iter + 1) % 10 == 0 or (a_iter + 1) == args.iters:
            (best_acc, best_tacc, best_changed,
             best_no_improve, best_val_mean, should_stop) = evalandprint(
                args, algclass, train_loaders, val_loaders, test_loaders,
                save_path, best_acc, best_tacc, a_iter, best_changed,
                best_no_improve=best_no_improve, best_val_mean=best_val_mean,
            )
            if should_stop:
                break

    # Load best checkpoint and extract metrics
    save_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_unseen{unseen_client_id}_seed{args.seed}.pth'
    )

    if os.path.exists(save_path):
        checkpoint = torch.load(save_path, weights_only=False)
        results = {
            'A_G': checkpoint.get('A_G', 0.0),
            'A_P': checkpoint.get('A_P', 0.0),
            'A_U': checkpoint.get('A_U', 0.0),
            'O_bar': checkpoint.get('O_bar', 0.0),
            'best_epoch': checkpoint.get('best_epoch', 0),
        }
    else:
        print(f"Warning: Checkpoint not found at {save_path}")
        results = {
            'A_G': 0.0,
            'A_P': 0.0,
            'A_U': 0.0,
            'O_bar': 0.0,
            'best_epoch': 0,
        }

    print("\n" + "=" * 80)
    print(f"Experiment with unseen client {unseen_client_id} completed!")
    print(f"A_G: {results['A_G']:.4f} | A_P: {results['A_P']:.4f} | A_U: {results['A_U']:.4f} | O: {results['O_bar']:.4f}")
    print("=" * 80)

    # 保存单次实验结果到文本文件
    single_result_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_unseen{unseen_client_id}_seed{args.seed}_result.txt'
    )
    with open(single_result_path, 'w') as f:
        f.write(f"Fed-ISIC2019 Leave-One-Out Experiment Result\n")
        f.write("=" * 80 + "\n")
        f.write(f"Algorithm: {args.alg}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Unseen Client: {unseen_client_id}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Best Epoch: {results['best_epoch']}\n")
        f.write("\n")
        f.write("Metrics:\n")
        f.write("-" * 80 + "\n")
        f.write(f"A_G (Global):        {results['A_G']:.4f}\n")
        f.write(f"A_P (Personalized):  {results['A_P']:.4f}\n")
        f.write(f"A_U (Unseen):        {results['A_U']:.4f}\n")
        f.write(f"O (Overall):         {results['O_bar']:.4f}\n")
        f.write("=" * 80 + "\n")

    print(f"Single experiment result saved to: {single_result_path}")

    return results


def main():
    args = parse_args()

    # Dataset-specific setup (mirrors main.py)
    if args.dataset == 'fed_isic2019':
        args.n_clients = 6
        args.num_classes = 8
        args.label_names = ISIC_LABEL_NAMES
    elif args.dataset == 'fed_gdr':
        args.n_clients = 6
        args.num_classes = 5
        args.label_names = GDR_LABEL_NAMES
    elif args.dataset == 'fed_camelyon17':
        args.n_clients = 5
        args.num_classes = 2
        args.label_names = CAMELYON_LABEL_NAMES
    elif args.dataset == 'fed_covidxr':
        args.n_clients = 5
        args.num_classes = 7
        args.label_names = COVIDXR_GLOBAL_LABELS
        args.client_label_names = COVIDXR_CLIENT_LABELS

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create save directory
    os.makedirs(args.save_path, exist_ok=True)

    print("\n" + "=" * 80)
    print("Fed-ISIC2019 Leave-One-Out Evaluation")
    print("=" * 80)
    print(f"Algorithm: {args.alg}")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Total clients: {args.n_clients}")
    print(f"Iterations: {args.iters}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch}")
    print(f"Seed: {args.seed}")
    print("=" * 80)

    # Run Leave-One-Out experiments. If --unseen_client_id is set (>=0)
    # only that single fold runs; otherwise all 6 folds run.
    if args.unseen_client_id >= 0:
        unseen_ids = [args.unseen_client_id]
    else:
        unseen_ids = list(range(args.n_clients))
    all_results = []
    for unseen_client_id in unseen_ids:
        exp_args = copy.deepcopy(args)
        results = run_single_experiment(exp_args, unseen_client_id)
        all_results.append(results)

    if len(all_results) == 1:
        # Single-fold mode: skip the aggregation/final-results-file logic.
        return

    # Compute average metrics
    print("\n\n" + "=" * 80)
    print("FINAL RESULTS - Average over 6 Leave-One-Out Experiments")
    print("=" * 80)

    avg_A_G = np.mean([r['A_G'] for r in all_results])
    avg_A_P = np.mean([r['A_P'] for r in all_results])
    avg_A_U = np.mean([r['A_U'] for r in all_results])
    avg_O = np.mean([r['O_bar'] for r in all_results])

    std_A_G = np.std([r['A_G'] for r in all_results])
    std_A_P = np.std([r['A_P'] for r in all_results])
    std_A_U = np.std([r['A_U'] for r in all_results])
    std_O = np.std([r['O_bar'] for r in all_results])

    print("\nPer-experiment results:")
    print("-" * 80)
    for i, r in enumerate(all_results):
        print(f"Unseen Client {i}: A_G={r['A_G']:.4f} | A_P={r['A_P']:.4f} | A_U={r['A_U']:.4f} | O={r['O_bar']:.4f}")

    print("\n" + "-" * 80)
    print("Average metrics:")
    print("-" * 80)
    print(f"A_G (Global):        {avg_A_G:.4f} ± {std_A_G:.4f}")
    print(f"A_P (Personalized):  {avg_A_P:.4f} ± {std_A_P:.4f}")
    print(f"A_U (Unseen):        {avg_A_U:.4f} ± {std_A_U:.4f}")
    print(f"O (Overall):         {avg_O:.4f} ± {std_O:.4f}")
    print("=" * 80)

    # Save final results
    final_results_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_final_results_seed{args.seed}.txt'
    )

    with open(final_results_path, 'w') as f:
        f.write("Fed-ISIC2019 Leave-One-Out Evaluation Results\n")
        f.write("=" * 80 + "\n")
        f.write(f"Algorithm: {args.alg}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Iterations: {args.iters}\n")
        f.write(f"Learning rate: {args.lr}\n")
        f.write(f"Batch size: {args.batch}\n")
        f.write("\n")
        f.write("Per-experiment results:\n")
        f.write("-" * 80 + "\n")
        for i, r in enumerate(all_results):
            f.write(f"Unseen Client {i}: A_G={r['A_G']:.4f} | A_P={r['A_P']:.4f} | A_U={r['A_U']:.4f} | O={r['O_bar']:.4f}\n")
        f.write("\n")
        f.write("Average metrics:\n")
        f.write("-" * 80 + "\n")
        f.write(f"A_G (Global):        {avg_A_G:.4f} ± {std_A_G:.4f}\n")
        f.write(f"A_P (Personalized):  {avg_A_P:.4f} ± {std_A_P:.4f}\n")
        f.write(f"A_U (Unseen):        {avg_A_U:.4f} ± {std_A_U:.4f}\n")
        f.write(f"O (Overall):         {avg_O:.4f} ± {std_O:.4f}\n")

    print(f"\nFinal results saved to: {final_results_path}")
    print("\nAll experiments completed!")


if __name__ == '__main__':
    main()
