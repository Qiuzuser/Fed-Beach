#!/usr/bin/env python3
"""
Leave-One-Out training script for Fed-ISIC2019 with 6 clients.

This script runs 6 experiments, each time leaving one client out as the unseen client.
Final metrics (A_G, A_P, A_U, O) are averaged over all 6 runs.
"""

import argparse
import math
import copy
import os
import random
import time

import numpy as np
import torch

from alg import algs
from util.clip_efficiency import CLIPEfficiencyTracker
from util.evalandprint import (
    PROTOCOL_VERSION,
    _experiment_fingerprint,
    evalandprint,
    load_resume,
    save_last_checkpoint,
)
from datautil.prepare_data import get_data, ISIC_LABEL_NAMES, GDR_LABEL_NAMES, CAMELYON_LABEL_NAMES, COVIDXR_GLOBAL_LABELS, COVIDXR_CLIENT_LABELS


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--alg', type=str, default='fedavglora',
                        help='Algorithm: fedavg | fedavglora | fedavglora_r16 | fedsalora | fedpego | ffalora | ...')
    parser.add_argument('--model', type=str, default=None,
                        help='Model: biomedclip_pego (fedpego default), biomedclip_lora (otherwise default), ...')
    parser.add_argument('--dataset', type=str, default='fed_isic2019')
    parser.add_argument('--root_dir', type=str, default='/public/qky/datasets/')
    parser.add_argument('--save_path', type=str, default='./CLIP_v3/ISIC/')

    # Training hyperparameters
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (FedAvg+LoRA: 2e-4; FedSA: 2e-2; PEGO: 5e-4; FedCLIP: 5e-5; otherwise: 1e-3)')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--iters', type=int, default=200, help='Maximum communication rounds')
    parser.add_argument('--wk_iters', type=int, default=1, help='Local iterations per round')
    parser.add_argument('--eval_every', type=int, default=5,
                        help='Evaluate every N completed rounds, and on the final round')
    parser.add_argument('--checkpoint_every', type=int, default=5,
                        help='Save the latest checkpoint every N completed rounds, '
                             'and at normal completion or early stopping; '
                             'best validation checkpoints are saved independently')

    # Model-specific parameters
    parser.add_argument('--lora_r', type=int, default=None, help='Rank per group (PEGO: 4; FedAvg+LoRA: 2; r16 comparison: 16; otherwise: 8)')
    parser.add_argument('--lora_alpha', type=float, default=None, help='LoRA alpha (FedAvg+LoRA: 1; FedSA-LoRA: 16; otherwise: 8)')
    parser.add_argument('--lora_dropout', type=float, default=None,
                        help='Dual-tower LoRA dropout (FedAvg+LoRA: 0.25; FedSA-LoRA: 0.05)')
    parser.add_argument('--lora_eta_min', type=float, default=1e-6,
                        help='FedAvg+LoRA cosine scheduler minimum learning rate')
    parser.add_argument('--pego_groups', type=int, default=4,
                        help='PEGO groups per Q/K/V projection; each has --lora_r rank')
    parser.add_argument('--pego_lambda', type=float, default=1e-3,
                        help='PEGO coefficient on summed Preserve + Diversify penalties')
    parser.add_argument('--sel_layers', '--last_k', dest='last_k', type=int, default=None,
                        help='Selective Layer FT: block budget (default 1); --last_k is a legacy name, not a positional rule')
    parser.add_argument('--sel_client_budgets', type=int, nargs='+', default=None,
                        help='Optional per-client block budgets in client order, including the held-out slot')
    parser.add_argument('--sel_balance', type=float, default=10.,
                        help='Layer-selection agreement penalty (paper DomainNet: 10; repository CLI default: 0)')
    parser.add_argument('--sel_gap', type=int, default=1, help='Reselect every N rounds; -1 selects only at round 1')
    parser.add_argument('--sel_batch', type=int, default=-1, help='Training batches for importance probing; -1 uses all')
    parser.add_argument('--sel_lr_decay', type=float, default=1., help='Official SGD round-wise LR decay factor')
    parser.add_argument('--sel_lr_decay_step', type=int, default=1, help='Rounds per SGD LR decay interval')

    # CLIP-AST: official dual-tower selection + ce_scl (caltech101.yaml).
    parser.add_argument('--ast_top_k', type=int, default=6,
                        help='CLIP-AST selected parameter tensors per Transformer block in EACH tower')
    parser.add_argument('--ast_search_epochs', type=int, default=1,
                        help='Extra source-client calibration epochs before federated training')
    parser.add_argument('--ast_image_weight', type=float, default=1.)
    parser.add_argument('--ast_text_weight', type=float, default=None,
                        help='Defaults to ast_image_weight, matching official main.py; explicit values are ablations')
    parser.add_argument('--ast_logit_weight', type=float, default=1.)

    # CLIP-Adapter: released visual module; paper LR with the referenced CoOp recipe.
    parser.add_argument('--adapter_ratio', type=float, default=.2,
                        help='CLIP-Adapter residual ratio (released code: 0.2)')
    parser.add_argument('--adapter_reduction', type=int, default=4,
                        help='CLIP-Adapter bottleneck reduction (released code: 4)')

    # Prompt-based method parameters
    parser.add_argument('--n_ctx', type=int, default=None,
                        help='Context tokens per prompt (TRIP: 4 per expert; otherwise: 16)')
    parser.add_argument('--n_ctx_local', type=int, default=8, help='Number of local context tokens')
    parser.add_argument('--ctx_init', type=str, default=None, help='Context initialization text')
    parser.add_argument('--prompt_warmup_lr', type=float, default=1e-5,
                        help='PromptFL constant learning rate during the first local epoch')
    parser.add_argument('--lam_ot', type=float, default=0.1, help='OT lambda for FedOTP')
    parser.add_argument('--ot_eps', type=float, default=0.1, help='OT epsilon for FedOTP')
    parser.add_argument('--ot_iters', type=int, default=50, help='OT iterations for FedOTP')
    parser.add_argument('--apt_heads', type=int, default=4, help='Number of attention heads for FedAPT')

    # TRIP: official optimizer/routing recipe with a matched total context budget.
    parser.add_argument('--trip_experts', type=int, default=4, help='TRIP text prompt experts')
    parser.add_argument('--trip_gamma', type=float, default=.8, help='TRIP learning-rate multiplier per round')
    parser.add_argument('--trip_anchor', type=float, default=1., help='TRIP official soft-teacher loss coefficient')
    parser.add_argument('--trip_capacity_train', type=float, default=1.)
    parser.add_argument('--trip_capacity_infer', type=float, default=2.)
    parser.add_argument('--trip_cluster_iters', type=int, default=100)
    parser.add_argument('--trip_text_chunk', type=int, default=8, help='TRIP text sequences per activation-checkpoint chunk')
    parser.add_argument('--trip_route_cache', type=int, default=4096, help='Maximum cached per-image TRIP routes (0 disables)')
    parser.add_argument('--trip_cpu_threads', type=int, default=4, help='Maximum CPU torch threads for TRIP routing and initialization')

    # FedTPG parameters
    parser.add_argument('--d_ctx', type=int, default=1, help='FedTPG prompt depth (number of injected layers)')
    parser.add_argument('--prompt_depth', type=int, default=0, help='FedTPG PromptTranslator self-attention depth')

    # FedPGP parameters
    parser.add_argument('--bottleneck', type=int, default=4, help='FedPGP low-rank bottleneck dimension')
    parser.add_argument('--fedpgp_mu', type=float, default=1.0, help='FedPGP contrastive loss weight')
    parser.add_argument('--fedpgp_temp', type=float, default=0.5, help='FedPGP contrastive temperature')

    # FedSelect parameters
    parser.add_argument('--la_epochs', type=int, default=1, help='FedSelect LocalAlt cycles per round; each cycle makes TWO full data passes')
    parser.add_argument('--fedselect_clip_grad', action='store_true', help='Official optional gradient clipping at 3.5; default disabled')
    parser.add_argument('--prune_percent', type=float, default=25, help='FedSelect mask promotion fraction per update (0-100)')
    parser.add_argument('--prune_target', type=float, default=80, help='FedSelect max local param fraction allowed (0-100)')
    parser.add_argument('--lth_epoch_iters', type=int, default=3, help='FedSelect rounds between mask updates')

    # Surgical FT parameters
    parser.add_argument('--tune_option', type=str, default='last_n',
                        help='SurgicalFT blocks to unfreeze: all|first_n|last_n|head_only|norm_head|patch_embed')
    parser.add_argument('--n_blocks', type=int, default=4, help='SurgicalFT number of blocks to unfreeze (for first_n/last_n)')
    parser.add_argument('--auto_tune', type=str, default='none', help='SurgicalFT per-param LR strategy: none|RGN|eb')
    parser.add_argument('--n_auto_batches', type=int, default=5, help='SurgicalFT batches for auto-tune weight estimation')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='Weight decay (FedAvg+LoRA: 0.01; FedSA-LoRA: 0; otherwise: 1e-4)')
    parser.add_argument('--lr_mlp', type=float, default=1e-4, help='FedMedCLIP: initial private MLP learning rate (official code default)')
    parser.add_argument('--fedmedclip_gamma', type=float, default=.97,
                        help='FedMedCLIP: multiply both learning rates by this per communication round')

    # Other settings
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--unseen_client_id', type=int, default=-1,
                        help='If >=0, only run that single unseen client; '
                             'otherwise run the full 6-fold loop.')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from the last saved checkpoint '
                             '({save_path}/{alg}_..._unseen{N}_seed{S}_last.pth) if present.')
    parser.add_argument('--record_details', action='store_true',
                        help='Save complete run config, sample manifest, per-round loss, '
                             'all evaluation-stage test metrics, source snapshot and plots.')
    parser.add_argument('--patience', type=int, default=8,
                        help='Early stopping patience in evaluation misses')
    parser.add_argument('--min_train_rounds', type=int, default=50,
                        help='Minimum completed rounds before early stopping')
    parser.add_argument('--min_delta', type=float, default=0.001,
                        help='Minimum X validation increase counted as improvement')

    args = parser.parse_args(argv)
    official_lora = args.alg in ('fedavglora', 'fedavglora_r16')
    official_fedsa = args.alg == 'fedsalora'
    official_pego = args.alg == 'fedpego'
    official_prompt = args.alg == 'promptfl'
    official_trip = args.alg == 'tripclip'
    official_fedclip = args.alg == 'fedclip'
    official_adapter = args.alg == 'clipadapter'
    official_ast = args.alg == 'clipast'
    if args.ast_text_weight is None:
        args.ast_text_weight = args.ast_image_weight
    official_fedmedclip = args.alg in ('fedmedclip', 'fedmedclip_full', 'fedmedclip_fam_only')
    official_selective = args.alg == 'lastkblocks'
    official_fedselect = args.alg == 'fedselect'
    if args.model is None:
        args.model = ('biomedclip_ast' if official_ast else
                      'biomedclip_fedselect' if official_fedselect else
                      'biomedclip_adapter' if official_adapter else
                      'biomedclip_lastkblocks' if official_selective else
                      'biomedclip_fedmedclip_full' if args.alg == 'fedmedclip_full' else
                      'biomedclip_fedmedclip' if official_fedmedclip else
                      'biomedclip_fedclip' if official_fedclip else
                      'biomedclip_pego' if official_pego else
                      ('biomedclip_trip' if official_trip else
                       ('biomedclip_prompt' if official_prompt else 'biomedclip_lora')))
    for name, value in {
        'lr': 2e-5 if official_ast else 1e-5 if official_adapter else 5e-2 if official_fedselect else 1e-2 if official_selective else 5e-5 if official_fedclip else (5e-4 if official_pego or official_trip or official_fedmedclip else (2e-4 if official_lora else (2e-2 if official_fedsa else 1e-3))),
        'last_k': 1 if official_selective else 4,
        'n_ctx': 4 if official_trip else 16,
        'lora_r': 16 if args.alg == 'fedavglora_r16' else (4 if official_pego else (2 if official_lora else 8)),
        'lora_alpha': float(args.lora_r or 4) if official_pego else (1.0 if official_lora else (16.0 if official_fedsa else 8.0)),
        'lora_dropout': 0.0 if official_pego else (0.05 if official_fedsa else 0.25),
        'weight_decay': (0.01 if official_ast else 0.0 if official_selective or official_fedselect else 0.02 if official_fedmedclip else 0.2 if official_fedclip else 1e-2 if official_trip else 5e-4 if official_prompt or official_adapter else
                         (0.0 if official_pego or official_fedsa else (1e-2 if official_lora else 1e-4))),
    }.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.lora_r <= 0:
        parser.error('--lora_r must be positive')
    if official_ast:
        if args.model != 'biomedclip_ast':
            parser.error('CLIP-AST requires --model biomedclip_ast (dual-tower original parameters)')
        if not 1 <= args.ast_top_k <= 16 or args.ast_search_epochs < 1:
            parser.error('CLIP-AST requires top_k in 1..16 and positive search epochs')
        if (not math.isfinite(args.lr) or args.lr <= 0 or args.iters < 1 or args.wk_iters < 1
                or args.batch < 1 or any(not math.isfinite(x) or x < 0 for x in (
                    args.weight_decay, args.ast_image_weight, args.ast_text_weight, args.ast_logit_weight))):
            parser.error('invalid CLIP-AST optimizer, loss weights, batch or training budget')
    if official_adapter:
        if args.model != 'biomedclip_adapter':
            parser.error('CLIP-Adapter requires --model biomedclip_adapter')
        if (not math.isfinite(args.lr) or args.lr <= 0
                or not math.isfinite(args.weight_decay) or args.weight_decay < 0
                or not math.isfinite(args.adapter_ratio) or not 0 <= args.adapter_ratio <= 1
                or not 1 <= args.adapter_reduction <= 512 or args.iters < 1 or args.wk_iters < 1):
            parser.error('invalid CLIP-Adapter learning rate, decay, ratio, reduction or epoch budget')
    if official_fedselect:
        if args.model != 'biomedclip_fedselect':
            parser.error('FedSelect requires --model biomedclip_fedselect (original visual blocks)')
        if args.wk_iters != 1 or args.la_epochs < 1:
            parser.error('FedSelect uses --wk_iters 1; --la_epochs controls two-pass LocalAlt cycles')
        if not math.isfinite(args.lr) or args.lr <= 0 or args.weight_decay != 0:
            parser.error('official FedSelect SGD requires positive lr and zero weight decay')
        if (not math.isfinite(args.prune_percent) or not 0 <= args.prune_percent <= 100
                or not math.isfinite(args.prune_target) or not 0 <= args.prune_target <= 100
                or args.lth_epoch_iters < 1):
            parser.error('invalid FedSelect personalization rate, stopping threshold or interval')
    if official_selective:
        if args.model != 'biomedclip_lastkblocks':
            parser.error('Selective Layer FT requires --model biomedclip_lastkblocks')
        if args.last_k < 1 or (args.sel_client_budgets is not None and any(k < 1 for k in args.sel_client_budgets)):
            parser.error('selective layer budgets must be positive')
        if args.weight_decay != 0 or not math.isfinite(args.lr) or args.lr <= 0:
            parser.error('official Selective Layer FT uses positive SGD lr and zero weight decay')
        if not math.isfinite(args.sel_balance) or args.sel_balance < 0:
            parser.error('--sel_balance must be finite and non-negative')
        if args.sel_gap == 0 or args.sel_gap < -1 or args.sel_batch == 0 or args.sel_batch < -1:
            parser.error('--sel_gap and --sel_batch must be -1 or positive')
        if (not math.isfinite(args.sel_lr_decay) or not 0 < args.sel_lr_decay <= 1
                or args.sel_lr_decay_step < 1):
            parser.error('invalid selective SGD decay configuration')
    if official_fedclip and args.model != 'biomedclip_fedclip':
        parser.error('FedCLIP requires --model biomedclip_fedclip (visual output adapter)')
    if official_fedmedclip:
        if args.model not in ('biomedclip_fedmedclip', 'biomedclip_fedmedclip_full'):
            parser.error('FedMedCLIP requires a biomedclip_fedmedclip model')
        if (not math.isfinite(args.fedmedclip_gamma) or not 0 < args.fedmedclip_gamma <= 1
                or any(not math.isfinite(v) or v < 0 for v in (args.lr, args.lr_mlp, args.weight_decay))):
            parser.error('invalid FedMedCLIP learning rate, decay or gamma')
    if official_trip:
        if args.model != 'biomedclip_trip' or args.ctx_init:
            parser.error('TRIP requires biomedclip_trip and randomly initialized prompt experts')
        if not 1 <= args.trip_experts <= 197 or args.n_ctx < 1:
            parser.error('TRIP requires 1..197 experts and positive context length')
        if not math.isfinite(args.trip_gamma) or not 0 < args.trip_gamma <= 1 \
                or not math.isfinite(args.trip_anchor) or args.trip_anchor < 0:
            parser.error('invalid TRIP learning-rate multiplier or anchor coefficient')
        if any(not math.isfinite(c) or c < 1 for c in (args.trip_capacity_train, args.trip_capacity_infer)):
            parser.error('TRIP capacity factors must be finite and at least one')
        if args.trip_cluster_iters < 1 or args.trip_text_chunk < 1 or args.trip_route_cache < 0 or args.trip_cpu_threads < 1:
            parser.error('invalid TRIP clustering, text chunk or cache size')
    if official_prompt and (args.n_ctx <= 0 or not math.isfinite(args.prompt_warmup_lr)
                            or not 0 <= args.prompt_warmup_lr <= args.lr):
        parser.error('PromptFL requires positive n_ctx and 0 <= prompt_warmup_lr <= lr')
    if args.pego_groups <= 0 or not math.isfinite(args.pego_lambda) or args.pego_lambda < 0:
        parser.error('--pego_groups must be positive and --pego_lambda finite and non-negative')
    if official_pego and (args.lora_dropout != 0 or args.lora_alpha != args.lora_r):
        parser.error('official PEGO uses no dropout and unit scaling (lora_alpha must equal lora_r)')
    if not 0 <= args.lora_dropout < 1:
        parser.error('--lora_dropout must be in [0, 1)')
    if official_lora and not 0 <= args.lora_eta_min <= args.lr:
        parser.error('--lora_eta_min must be between zero and --lr')
    if args.eval_every <= 0:
        parser.error('--eval_every must be positive')
    if args.checkpoint_every <= 0:
        parser.error('--checkpoint_every must be positive')
    if args.patience < 0:
        parser.error('--patience must be non-negative')
    if args.min_train_rounds < 0:
        parser.error('--min_train_rounds must be non-negative')
    if args.min_delta < 0:
        parser.error('--min_delta must be non-negative')
    return args


def _should_evaluate(round_num, total_rounds, eval_every):
    """Return whether a completed, one-based round is an evaluation round."""
    return round_num % eval_every == 0 or round_num == total_rounds


def _format_bytes(n_bytes):
    value = float(n_bytes)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024.0 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024.0


def _format_count(count):
    value = float(count)
    for suffix in ('', 'K', 'M', 'B', 'T'):
        if abs(value) < 1000.0 or suffix == 'T':
            return f'{value:.1f}{suffix}' if suffix else str(int(value))
        value /= 1000.0


def _mean_std(values):
    finite = [float(value) for value in values
              if value is not None and np.isfinite(float(value))]
    if not finite:
        return None
    return float(np.mean(finite)), float(np.std(finite))


def _format_efficiency_stat(name, stats):
    if stats is None:
        return '-'
    avg, deviation = stats
    if name.endswith('Bytes'):
        return f'{_format_bytes(avg)} ± {_format_bytes(deviation)}'
    if name.endswith('Params'):
        return f'{_format_count(avg)} ± {_format_count(deviation)}'
    if name == 'Trainable Percentage':
        return f'{avg:.2f}% ± {deviation:.2f}%'
    return f'{avg:.2f} ± {deviation:.2f}'


def _seed_single_experiment(args):
    """Reset every protocol RNG before constructing a fold's data and model."""
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.random_state = np.random.RandomState(args.seed)


def _require_complete_results(results):
    required = ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar')
    missing = [name for name in required if results.get(name) is None]
    if missing:
        raise RuntimeError(
            'experiment did not produce complete metrics: ' + ', '.join(missing))
    invalid = [name for name in required
               if not np.isfinite(float(results[name]))]
    if invalid:
        raise RuntimeError(
            'experiment produced non-finite metrics: ' + ', '.join(invalid))
    if not isinstance(results.get('best_round'), int) or results['best_round'] < 1:
        raise RuntimeError('experiment did not produce a valid best round')
    return results


def _write_single_result(args, result_path, results):
    _require_complete_results(results)
    efficiency = results.get('efficiency') or {}
    overall = efficiency.get('overall', {})
    clients = efficiency.get('clients', {})
    visible_clients = efficiency.get('visible_client_ids', [])
    upload = int(overall.get('cumulative_upload_bytes', 0))
    download = int(overall.get('cumulative_download_bytes', 0))
    deployed_trainable = int(overall.get('deployed_trainable_params', 0))
    deployed_total = int(overall.get('deployed_total_params', 0))
    reference_total = int(overall.get('reference_total_params', deployed_total))
    deployed_percent = (
        100.0 * deployed_trainable / reference_total if reference_total else 0.0)

    with open(result_path, 'w') as result_file:
        result_file.write('Leave-One-Out CLIP Experiment Result\n')
        result_file.write('=' * 80 + '\n')
        result_file.write(f'Protocol version: {PROTOCOL_VERSION}\n')
        result_file.write(
            f'Experiment fingerprint: {_experiment_fingerprint(args)}\n')
        result_file.write(f'Algorithm: {args.alg}\n')
        result_file.write(f'Model: {args.model}\n')
        result_file.write(f'Dataset: {args.dataset}\n')
        result_file.write(f'Unseen client: {results["unseen_client"]}\n')
        result_file.write(f'Seed: {args.seed}\n')
        result_file.write(f'Rounds configured: {args.iters}\n')
        result_file.write(f'Batch size: {args.batch}\n')
        result_file.write(f'Learning rate: {args.lr}\n')
        if args.alg == 'fedselect':
            result_file.write(f'LocalAlt cycles per round: {args.la_epochs}\n')
            result_file.write(f'Actual training data passes per round: {2 * args.la_epochs}\n')
            result_file.write('FedSelect G/U: shared-coordinate server average; all-private coordinates zero\n')
        result_file.write(f'Local iterations: {args.wk_iters}\n')
        result_file.write(f'Evaluate every: {args.eval_every}\n')
        result_file.write(f'Patience: {args.patience}\n')
        result_file.write(f'Minimum training rounds: {args.min_train_rounds}\n')
        result_file.write(f'Minimum delta: {args.min_delta}\n')
        result_file.write(f'Best round: {results["best_round"]}\n\n')
        result_file.write(f'Actual training rounds: {results.get("stopped_round", efficiency.get("completed_rounds", 0))}\n')
        selection = results.get('selection_phase')
        if selection:
            result_file.write(
                f'Additional selection phases: {selection["phases"]}; '
                f'{selection["extra_epochs_per_visible_client"]} search epoch(s) per visible client\n')
            result_file.write(f'Search candidate parameters per client: {selection["candidate_params_per_client"]}\n')
            result_file.write(f'Search optimizer steps across clients: {selection["total_search_optimizer_steps"]}\n')
            result_file.write(f'Search training seconds across clients: {selection["total_search_training_seconds"]:.6f}\n')
            result_file.write('Search communication and training peak memory are included in cumulative costs below\n')
        result_file.write('P timing: after aggregation/broadcast, retaining private parameters\n')

        for name in ('G_val', 'P_val', 'X_val'):
            result_file.write(f'{name}: {float(results[name]):.4f}\n')
        result_file.write(f'A_G (Global): {float(results["A_G"]):.4f}\n')
        result_file.write(f'A_P (Personalized): {float(results["A_P"]):.4f}\n')
        result_file.write(f'A_U (Unseen): {float(results["A_U"]):.4f}\n')
        result_file.write(f'O_bar (Overall): {float(results["O_bar"]):.4f}\n\n')

        result_file.write(
            f'Trainable Params (M / % of full BiomedCLIP): {deployed_trainable / 1e6:.2f}M '
            f'({deployed_percent:.2f}%)\n')
        result_file.write(
            f'Deployed trainable parameters: {deployed_trainable} '
            f'({deployed_percent:.6f}%)\n')
        result_file.write(f'Deployed total parameters: {deployed_total}\n')
        result_file.write(f'Full BiomedCLIP reference parameters: {reference_total}\n')
        for client_idx in visible_clients:
            stats = clients.get(client_idx, clients.get(str(client_idx), {}))
            trainable = int(stats.get('trainable_params', 0))
            total = int(stats.get('total_params', 0))
            percent = 100.0 * trainable / total if total else 0.0
            result_file.write(
                f'Client {client_idx} deployed parameters: {trainable}/{total} '
                f'({percent:.6f}% trainable), peak memory '
                f'{_format_bytes(stats.get("peak_cuda_bytes", 0))}\n')
        result_file.write(f'Cumulative upload through stop: {_format_bytes(upload)}\n')
        result_file.write(f'Cumulative download through stop: {_format_bytes(download)}\n')
        result_file.write(
            f'Cumulative communication through stop: '
            f'{_format_bytes(upload + download)}\n')
        result_file.write(
            f'Overall peak memory: '
            f'{_format_bytes(overall.get("peak_cuda_bytes", 0))}\n')
        result_file.write(
            ('Comm. scope: actual FP16+zlib FAM packet bytes including tensor metadata, upload + download '
             if args.alg in ('fedmedclip', 'fedmedclip_full', 'fedmedclip_fam_only') else
             'Comm. scope: selected block uploads + changed-block union download to each visible client, '
             'actual tensor dtype; includes FP32 score uploads and int64 selection-index downloads; '
             if args.alg == 'lastkblocks' else
             'Comm. scope: shared-coordinate tensor bytes at actual dtype plus dense bool-mask uploads, '
             'shared values only on download; private and frozen values excluded; '
             if args.alg == 'fedselect' else
             'Comm. scope: selected dual-tower parameters up/down at actual dtype; '
             'includes one-off FP32 selection-score uploads and int64 selected-index downloads; '
             if args.alg == 'clipast' else
             'Comm. scope: estimated tensor bytes at actual dtype, upload + download ') +
            'through actual stop; includes FedSA B collection once per evaluation; '
            'excludes initial backbone distribution, centralized evaluation model '
            'dispatch, scalar metrics and transport overhead\n')
        result_file.write(
            f'Evaluation upload bytes: {overall.get("evaluation_upload_bytes", 0)}\n')
        result_file.write(
            'Memory scope: maximum over clients of training-stage PyTorch peak '
            'allocated memory; excludes evaluation/generation and reserved cache' +
            ('; includes all-block gradient probes for layer selection'
             if args.alg == 'lastkblocks' else
             '; includes dual-tower search training, search AdamW state and frozen teacher'
             if args.alg == 'clipast' else '') + '\n')


def run_single_experiment(args, unseen_client_id):
    """Run a single Leave-One-Out experiment with one client held out."""

    print("\n" + "=" * 80)
    print(f"Leave-One-Out Experiment: Unseen Client = {unseen_client_id}")
    print("=" * 80)

    # Each fold starts from the same configured seed, independent of run order.
    args.unseen_client = unseen_client_id
    _seed_single_experiment(args)

    # Load data
    print(f"\nLoading data with client {unseen_client_id} as unseen...")
    data_obj = get_data(args.dataset)
    train_loaders, val_loaders, test_loaders = data_obj(args)

    # Get participating clients (exclude unseen)
    trained_clients = [i for i in range(args.n_clients) if i != unseen_client_id]
    print(f"Participating clients: {trained_clients}")
    print(f"Unseen client: {unseen_client_id}")

    # Initialize algorithm and efficiency accounting for deployed clients only.
    print(f"\nInitializing algorithm: {args.alg}")
    algclass = algs.get_algorithm_class(args.alg)(args)
    attach_train_loaders = getattr(algclass, 'attach_train_loaders', None)
    if attach_train_loaders is not None:
        attach_train_loaders(train_loaders)
    attach_eval_loaders = getattr(algclass, 'attach_eval_loaders', None)
    if attach_eval_loaders is not None:
        attach_eval_loaders(val_loaders, test_loaders)
    tracker = CLIPEfficiencyTracker(
        algclass, visible_client_ids=trained_clients)

    # Training loop state
    best_acc = [0.0] * args.n_clients
    best_tacc = [0.0] * args.n_clients
    best_changed = False
    best_no_improve = 0
    best_val_mean = None
    best_val_metrics = {'G_val': None, 'P_val': None, 'X_val': None}
    start_iter = 0

    save_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_unseen{unseen_client_id}_seed{args.seed}.pth'
    )
    if getattr(args, 'record_details', False):
        from util.clip_recording import write_run_config
        write_run_config(args, algclass, (train_loaders, val_loaders, test_loaders),
                         save_path, tracker)

    # Optional: resume only from a complete protocol-v3 checkpoint.
    if getattr(args, 'resume', False):
        resumed = load_resume(algclass, save_path, tracker=tracker)
        if resumed is not None:
            start_iter = resumed['start_iter']
            if resumed.get('best_acc') is not None:
                best_acc = resumed['best_acc']
            if resumed.get('best_tacc') is not None:
                best_tacc = resumed['best_tacc']
            best_no_improve = resumed.get('best_no_improve', 0)
            best_val_mean = resumed.get('best_val_mean')
            best_val_metrics.update(resumed.get('best_val_metrics', {}))
            print(f"[resume] continuing at round {start_iter + 1} "
                  f"(best_X={best_val_mean}, no_improve={best_no_improve})")
        else:
            print("[resume] no compatible checkpoint found, starting fresh")

    print(f"\nStarting training for {args.iters} rounds "
          f"(next round={start_iter + 1})...")
    for a_iter in range(start_iter, args.iters):
        round_num = a_iter + 1
        print(f"\n--- Round {round_num}/{args.iters} ---")

        prepare_round = getattr(algclass, 'prepare_round', None)
        if prepare_round is not None:
            prepare_round(a_iter, train_loaders, tracker=tracker)

        # One memory bracket covers all wk_iters work for a given client.
        for client_idx in trained_clients:
            with tracker.track_client_cuda(client_idx, args.device):
                for local_epoch in range(args.wk_iters):
                    # Algorithm internals retain the historical zero-based
                    # a_iter contract; reporting/checkpoint rounds are one-based.
                    started = time.monotonic()
                    train_result = algclass.client_train(
                        client_idx, train_loaders[client_idx], a_iter)
                    if getattr(args, 'record_details', False):
                        from util.clip_recording import record_training
                        record_training(save_path, round_num, client_idx, local_epoch + 1,
                                        train_result[0], time.monotonic() - started,
                                        len(train_loaders[client_idx].dataset),
                                        components=(train_result[2] if len(train_result) > 2
                                                    and isinstance(train_result[2], dict) else None))
                        print(f' Local client-{client_idx:02d} | Round:{round_num} '
                              f'| Train Loss: {train_result[0]:.6f}', flush=True)

        # Account exactly one exchange, and only after successful aggregation.
        algclass.server_aggre()
        tracker.complete_round()
        if getattr(args, 'record_details', False) and hasattr(algclass, 'clip_round_record'):
            from util.clip_recording import record_algorithm_round
            record_algorithm_round(save_path, algclass.clip_round_record())

        should_evaluate = _should_evaluate(
            round_num, args.iters, args.eval_every)
        checkpoint_due = _should_evaluate(
            round_num, args.iters, getattr(args, 'checkpoint_every', 5))
        # Best saves follow validation maxima; latest saves follow their own
        # cadence. evalandprint also saves latest when early stopping triggers.
        if should_evaluate:
            (best_acc, best_tacc, best_changed,
             best_no_improve, best_val_mean, should_stop) = evalandprint(
                args, algclass, train_loaders, val_loaders, test_loaders,
                save_path, best_acc, best_tacc, a_iter, best_changed,
                best_no_improve=best_no_improve,
                best_val_mean=best_val_mean,
                tracker=tracker,
                best_val_metrics=best_val_metrics,
                save_latest=checkpoint_due,
            )
            if should_stop:
                break
        elif checkpoint_due:
            save_last_checkpoint(
                algclass, save_path, round_num, best_acc, best_tacc,
                best_no_improve, best_val_mean, tracker=tracker,
                best_val_metrics=best_val_metrics,
            )

    # Load best checkpoint and extract metrics
    if not os.path.exists(save_path):
        raise RuntimeError(
            f'experiment completed without a best checkpoint: {save_path}')

    checkpoint = torch.load(
        save_path, map_location='cpu', weights_only=False)
    if checkpoint.get('protocol_version') != PROTOCOL_VERSION:
        raise RuntimeError(f'best checkpoint uses an incompatible protocol: {save_path}')
    if checkpoint.get('experiment_fingerprint') != _experiment_fingerprint(args):
        raise RuntimeError(
            f'best checkpoint configuration does not match this experiment: '
            f'{save_path}')
    results = _require_complete_results({
        'unseen_client': unseen_client_id,
        'A_G': checkpoint.get('A_G'),
        'A_P': checkpoint.get('A_P'),
        'A_U': checkpoint.get('A_U'),
        'O_bar': checkpoint.get('O_bar'),
        'G_val': checkpoint.get('G_val'),
        'P_val': checkpoint.get('P_val'),
        'X_val': checkpoint.get('X_val'),
        'best_round': checkpoint.get('best_round'),
        'stopped_round': tracker.completed_rounds,
        'best_efficiency': checkpoint.get(
            'best_efficiency', checkpoint.get('efficiency')),
        'efficiency': tracker.snapshot(),
    })

    print("\n" + "=" * 80)
    selection_summary = getattr(algclass, 'clip_selection_summary', None)
    if selection_summary is not None:
        results['selection_phase'] = selection_summary()
    print(f"Experiment with unseen client {unseen_client_id} completed!")
    print(f"A_G: {results['A_G']:.4f} | A_P: {results['A_P']:.4f} "
          f"| A_U: {results['A_U']:.4f} | O: {results['O_bar']:.4f}")
    print("=" * 80)

    single_result_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_unseen{unseen_client_id}_seed{args.seed}_result.txt'
    )
    _write_single_result(args, single_result_path, results)
    if getattr(args, 'record_details', False):
        from util.clip_recording import record_final
        record_final(save_path, results)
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

    # Set every RNG used by the protocol, including algorithm-side selection.
    _seed_single_experiment(args)

    # Zero-shot is a single evaluation round and must not inherit the normal
    # 50-round training floor.
    if args.alg == 'zeroshot':
        args.iters = 1
        args.min_train_rounds = 0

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

    # Every included fold is complete; missing metrics fail before aggregation.
    completed_results = [_require_complete_results(result)
                         for result in all_results]
    completed_count = len(completed_results)
    print("\n\n" + "=" * 80)
    print(f"FINAL RESULTS - Average over {completed_count} completed "
          "Leave-One-Out Experiments")
    print("=" * 80)

    metric_names = ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar')
    averages = {
        name: float(np.mean([float(result[name])
                            for result in completed_results]))
        for name in metric_names
    }
    deviations = {
        name: float(np.std([float(result[name])
                           for result in completed_results]))
        for name in metric_names
    }
    efficiency_values = {
        'Best Round': [result.get('best_round') for result in completed_results],
        'Actual Training Rounds': [result.get('stopped_round') for result in completed_results],
        'Trainable Params': [],
        'Total Params': [],
        'Trainable Percentage': [],
        'Communication Bytes': [],
        'Peak Memory Bytes': [],
    }
    for result in completed_results:
        overall = (result.get('efficiency') or {}).get('overall', {})
        trainable = overall.get('deployed_trainable_params')
        total = overall.get('reference_total_params', overall.get('deployed_total_params'))
        upload = overall.get('cumulative_upload_bytes')
        download = overall.get('cumulative_download_bytes')
        efficiency_values['Trainable Params'].append(trainable)
        efficiency_values['Total Params'].append(total)
        efficiency_values['Trainable Percentage'].append(
            100.0 * trainable / total
            if trainable is not None and total else None)
        efficiency_values['Communication Bytes'].append(
            upload + download
            if upload is not None and download is not None else None)
        efficiency_values['Peak Memory Bytes'].append(
            overall.get('peak_cuda_bytes'))
    efficiency_stats = {
        name: _mean_std(values) for name, values in efficiency_values.items()
    }

    print("\nPer-experiment results:")
    print("-" * 80)
    for result in completed_results:
        print(
            f"Unseen Client {result['unseen_client']}: "
            f"G={result['G_val']:.4f} | P={result['P_val']:.4f} "
            f"| X={result['X_val']:.4f} | A_G={result['A_G']:.4f} "
            f"| A_P={result['A_P']:.4f} | A_U={result['A_U']:.4f} "
            f"| O={result['O_bar']:.4f}")

    print("\n" + "-" * 80)
    print("Average metrics:")
    print("-" * 80)
    for name in metric_names:
        print(f"{name:16s} {averages[name]:.4f} ± {deviations[name]:.4f}")
    print("\nEfficiency averages through actual training stop:")
    for name, stats in efficiency_stats.items():
        print(f'{name:24s} {_format_efficiency_stat(name, stats)}')
    print("=" * 80)

    final_results_path = os.path.join(
        args.save_path,
        f'{args.alg}_{args.model}_final_results_seed{args.seed}.txt'
    )

    with open(final_results_path, 'w') as result_file:
        result_file.write("Leave-One-Out CLIP Evaluation Results\n")
        result_file.write("=" * 80 + "\n")
        result_file.write(f"Protocol version: {PROTOCOL_VERSION}\n")
        result_file.write(f"Completed folds: {completed_count}\n")
        result_file.write(f"Algorithm: {args.alg}\n")
        result_file.write(f"Model: {args.model}\n")
        result_file.write(f"Dataset: {args.dataset}\n")
        result_file.write(f"Seed: {args.seed}\n")
        result_file.write(f"Rounds configured: {args.iters}\n")
        result_file.write(f"Learning rate: {args.lr}\n")
        result_file.write(f"Batch size: {args.batch}\n")
        result_file.write(f"Local iterations: {args.wk_iters}\n")
        result_file.write(f"Evaluate every: {args.eval_every}\n")
        result_file.write(f"Patience: {args.patience}\n")
        result_file.write(f"Minimum training rounds: {args.min_train_rounds}\n")
        result_file.write(f"Minimum delta: {args.min_delta}\n\n")
        result_file.write("Per-experiment results:\n")
        result_file.write("-" * 80 + "\n")
        for result in completed_results:
            result_file.write(
                f"Unseen Client {result['unseen_client']} "
                f"(best round {result['best_round']}, actual rounds {result['stopped_round']}): "
                f"G={result['G_val']:.4f} | P={result['P_val']:.4f} "
                f"| X={result['X_val']:.4f} | A_G={result['A_G']:.4f} "
                f"| A_P={result['A_P']:.4f} | A_U={result['A_U']:.4f} "
                f"| O_bar={result['O_bar']:.4f}\n")
        result_file.write("\nEfficiency through each actual training stop:\n")
        result_file.write("-" * 80 + "\n")
        for result in completed_results:
            overall = (result.get('efficiency') or {}).get('overall', {})
            upload = int(overall.get('cumulative_upload_bytes', 0))
            download = int(overall.get('cumulative_download_bytes', 0))
            result_file.write(
                f"Unseen Client {result['unseen_client']}: "
                f"parameters={int(overall.get('deployed_trainable_params', 0))}/"
                f"{int(overall.get('reference_total_params', 0))} (full BiomedCLIP reference) | "
                f"communication={_format_bytes(upload + download)} | "
                f"peak_memory={_format_bytes(overall.get('peak_cuda_bytes', 0))}\n")
        result_file.write("\nFull leave-one-out averages:\n")
        result_file.write("-" * 80 + "\n")
        for name in metric_names:
            result_file.write(
                f"{name:16s} {averages[name]:.4f} ± {deviations[name]:.4f}\n")
        result_file.write("\nEfficiency averages through actual training stop:\n")
        result_file.write("-" * 80 + "\n")
        for name, stats in efficiency_stats.items():
            result_file.write(
                f'{name:24s} {_format_efficiency_stat(name, stats)}\n')

    print(f"\nFinal results saved to: {final_results_path}")
    print("\nAll experiments completed!")


if __name__ == '__main__':
    main()
