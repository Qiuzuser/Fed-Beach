#!/usr/bin/env python3
"""
Main training script for VLM federated experiments.

Supported algorithms: full FedAvg plus the twelve methods in docs/VLM_METHODS.md.

Example:
    # FedLoRA training (200 rounds)
    python main_vlm.py --alg fedavglora_vlm --iters 200 --lr 2e-4 --lora_r 16

    # Resume from checkpoint
    python main_vlm.py --alg fedavglora_vlm --resume

    # Custom model path
    python main_vlm.py --alg fedavglora_vlm \
        --model_name /path/to/llava-med \
        --root_dir /data/zlh/datasets/
"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import numpy as np
import torch

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

from alg.algs_vlm import VLM_ALGORITHMS, get_vlm_algorithm
from datautil.prepare_data_vlm import fed_slake_vlm, N_VLM_CLIENTS, CLIENT_NAMES
from util.evalandprint_vlm import (
    evalandprint_vlm, load_vlm_resume, load_vlm_checkpoint, save_vlm_last_checkpoint,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Federated VLM (LLaVA-Med) experiments')
    # Algorithm & model
    p.add_argument('--alg', type=str, default='fedavglora_vlm',
                   choices=VLM_ALGORITHMS)
    p.add_argument('--model_name', type=str,
                   default='/data/zlh/models/llava-med-v1.5-mistral-7b',
                   help='HuggingFace model ID or local path')
    # Data
    p.add_argument('--root_dir', type=str,
                   default='/data/zlh/datasets/',
                   help='Root directory containing SLAKE/ and VQA-RAD/')
    p.add_argument('--save_path', type=str, default='./VLM_v3/',
                   help='Directory to save checkpoints and logs')
    # Training
    p.add_argument('--lr', type=float, default=None,
                   help='Full FedAvg 2e-5; FedSA 0.005; PEGO/TRIP 5e-4; PromptFL/FedPGP/FedSDAF 1e-3; FedDAT 1e-4; C2A 3e-4; Selective Layer FT/SubFLOT 0.01; otherwise 2e-4')
    p.add_argument('--warmup_ratio', type=float, default=None,
                   help='Full FedAvg: 0.03; FedDAT: 0.1; LoRA methods: 0; PromptFL uses its own epoch warmup')
    p.add_argument('--adam_beta1', type=float, default=0.9,
                   help='Full FedAvg / FedAvg+LoRA AdamW, or PEGO Adam beta1')
    p.add_argument('--adam_beta2', type=float, default=0.999,
                   help='Full FedAvg / FedAvg+LoRA AdamW, or PEGO Adam beta2')
    p.add_argument('--adam_epsilon', type=float, default=1e-8,
                   help='Full FedAvg / FedAvg+LoRA AdamW, or PEGO Adam epsilon')
    p.add_argument('--batch', type=int, default=16,
                   help='Batch size per client')
    p.add_argument('--iters', type=int, default=200,
                   help='Total communication rounds')
    p.add_argument('--wk_iters', type=int, default=0,
                   help='Legacy alias: only 0 (full epoch) is supported; use --local_epochs')
    p.add_argument('--local_epochs', type=int, default=1,
                   help='Complete local epochs per communication round')
    p.add_argument('--eval_every', type=int, default=5,
                   help='Evaluate every N rounds')
    p.add_argument('--checkpoint_every', type=int, default=10,
                   help='Save latest checkpoint every N rounds and at completion or early stopping; '
                        'best validation checkpoints are saved independently')
    # LoRA
    p.add_argument('--fedsa_recipe', choices=('official', 'fedavg_lora'), default='official',
                   help='FedSA: original SGD recipe, or match FedAvg+LoRA while retaining private B')
    p.add_argument('--fedsa_update_precision', choices=('bf16', 'fp32'), default='bf16',
                   help='FedSA only: FP32 master SGD updates and snapshots; model compute stays BF16')
    p.add_argument('--lora_r', type=int, default=None,
                   help='FedAvg+LoRA: 16; PEGO: 4 per group; other LoRA methods: 8')
    p.add_argument('--lora_alpha', type=float, default=None,
                   help='FedAvg+LoRA: 1; PEGO: rank (unit scaling); other LoRA methods: 16')
    p.add_argument('--lora_dropout', type=float, default=None,
                   help='LoRA branch dropout: FedAvg+LoRA 0.25; FedSA-LoRA 0.05; PEGO 0')
    p.add_argument('--lora_eta_min', type=float, default=1e-6,
                   help='FedAvg+LoRA only: cosine minimum learning rate')
    p.add_argument('--pego_groups', type=int, default=4,
                   help='PEGO independent LoRA groups per projection')
    p.add_argument('--pego_lambda', type=float, default=1e-3,
                   help='Coefficient of the full Preserve + Diversify L1 sum')
    p.add_argument('--pego_chunk_rows', type=int, default=256,
                   help='Row tile size for exact PEGO regularization (memory control)')
    # PromptFL
    p.add_argument('--n_prompt', type=int, default=16,
                   help='Input soft tokens; for TRIP, total token parameter budget across all experts')
    p.add_argument('--prompt_warmup_lr', type=float, default=1e-5,
                   help='PromptFL: constant learning rate for the first local epoch')
    p.add_argument('--fedpgp_rank', type=int, default=4,
                   help='FedPGP private input-prompt factorization rank')
    p.add_argument('--fedpgp_mu', type=float, default=1., help='FedPGP contrastive loss coefficient')
    p.add_argument('--fedpgp_temp', type=float, default=.5, help='FedPGP contrastive temperature')
    p.add_argument('--trip_experts', type=int, default=4, help='TRIP experts; each has n_prompt / experts tokens')
    p.add_argument('--trip_capacity_train', type=float, default=1.)
    p.add_argument('--trip_capacity_infer', type=float, default=2.)
    p.add_argument('--trip_anchor', type=float, default=1., help='TRIP reverse-KL coefficient for the VQA adaptation')
    p.add_argument('--trip_gamma', type=float, default=.8, help='TRIP learning-rate multiplier per round')
    p.add_argument('--trip_cluster_iters', type=int, default=100)
    p.add_argument('--trip_cache_size', type=int, default=4096, help='Maximum cached image routing weights')
    p.add_argument('--trip_cpu_threads', type=int, default=4)
    p.add_argument('--trip_loss_chunk_tokens', type=int, default=128, help='Answer vocabulary loss chunk size')
    # FedDAT / C2A / FedSDAF
    p.add_argument('--adapter_size', type=int, default=None,
                   help='Bottleneck width; C2A 16; FedDAT hidden_size/16; FedSDAF hidden_size/4')
    p.add_argument('--c2a_task_dim', type=int, default=8, help='C2A context/layer embedding dimension')
    p.add_argument('--c2a_con_dim', type=int, default=32, help='C2A hypernetwork factor dimension (source CLI default)')
    # FedDAT MKD coefficients
    p.add_argument('--dat_alpha', type=float, default=None,
                   help='Shared update: (answer CE + dat_alpha*T^2*KL(As‖DAT))/2')
    p.add_argument('--dat_beta', type=float, default=None,
                   help='Private update: (answer CE + dat_beta*T^2*KL(DAT‖As))/2')
    p.add_argument('--dat_reduction_factor', type=int, default=16,
                   help='Official adapter reduction factor; Mistral-7B width 4096/16=256')
    p.add_argument('--dat_temperature', type=float, default=3.)
    p.add_argument('--dat_schedule_epochs', type=int, default=15,
                   help='Official num_epochs scheduler horizon multiplier, NOT local training epochs')
    # Selective Layer FT (fed_sel_tune strategy=pro)
    p.add_argument('--sel_layers', type=int, default=1, help='Decoder blocks per client; projector is outside budget')
    p.add_argument('--sel_client_budgets', type=int, nargs='+', default=None,
                   help='Optional explicit block budget for each visible SLAKE client')
    p.add_argument('--sel_balance', type=float, default=0.,
                   help='Source CLI default 0 disables agreement penalty; nonzero enables joint regulation')
    p.add_argument('--sel_gap', type=int, default=1, help='Select every N rounds; -1 selects once')
    p.add_argument('--sel_batch', type=int, default=-1, help='Training batches for gradient scores; -1 uses full loader')
    p.add_argument('--sel_lr_decay', type=float, default=1.)
    p.add_argument('--sel_lr_decay_step', type=int, default=1)
    # SPIDER, reconstruction PDF pp35–40.
    p.add_argument('--spider_layers', type=int, default=2, help='SPIDER last L decoder block candidates')
    p.add_argument('--spider_projector_lr', type=float, default=2e-5)
    p.add_argument('--spider_scheduler', choices=['linear', 'cosine', 'constant'], default='linear',
                   help='Released TrainingArguments inherits HF linear/no-warmup defaults')
    p.add_argument('--spider_max_grad_norm', type=float, default=1.)
    # SubFLOT structured adaptation, reconstruction PDF pp23–35.
    p.add_argument('--subflot_budget_ratio', type=float, default=.05,
                   help='Trainable attention/MLP parameter cap / full LLM; projector is additional')
    p.add_argument('--subflot_client_budgets', type=float, nargs='+', default=None,
                   help='Optional budget ratios per visible client (not number of modules)')
    p.add_argument('--subflot_mlp_groups', type=int, default=32)
    p.add_argument('--subflot_mu', type=float, default=.5, help='Source SAR proximal strength')
    p.add_argument('--subflot_dynamic_mu', type=int, choices=[0, 1], default=1)
    p.add_argument('--subflot_mix_ratio', type=float, default=.5, help='Source global/history anchor mixture')
    p.add_argument('--subflot_lr_decay', type=float, default=1.,
                   help='Per-round factor; default 1 corresponds to source learning_rate_decay=False')
    # Other
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--fp16', action='store_true', default=True,
                   help='Legacy flag name; actual model precision is BF16, not FP16')
    p.add_argument('--gradient_checkpointing', action='store_true', default=True,
                   help='启用梯度检查点节省激活值显存（训练慢~30%%，节省~1.5GB）')
    p.add_argument('--weight_decay', type=float, default=None,
                   help='FedAvg+LoRA/TRIP/FedDAT/C2A: 0.01; PromptFL/FedPGP/FedSDAF: 5e-4; otherwise 0')
    p.add_argument('--patience', type=int, default=8,
                   help='Early stopping patience: #evals with no val improvement (0 = disabled)')
    p.add_argument('--min_train_rounds', type=int, default=50,
                   help='Minimum completed rounds before early stopping is allowed')
    p.add_argument('--min_delta', type=float, default=0.001,
                   help='Min val-acc gain to count as an improvement (early stopping)')
    p.add_argument('--resume', action='store_true',
                   help='Resume from last checkpoint if available')
    p.add_argument('--max_new_tokens', type=int, default=32,
                   help='Max tokens to generate during evaluation')
    args = p.parse_args(argv)
    matched_fedsa = args.alg == 'fedsalora_vlm' and args.fedsa_recipe == 'fedavg_lora'
    if args.fedsa_recipe != 'official' and not matched_fedsa:
        p.error('--fedsa_recipe applies only to fedsalora_vlm')
    if matched_fedsa and args.fedsa_update_precision != 'bf16':
        p.error('FedAvg+LoRA recipe comparison requires --fedsa_update_precision bf16')
    if matched_fedsa:
        for key, default in {'lr': 2e-4, 'lora_r': 16, 'lora_alpha': 1.,
                             'lora_dropout': .25, 'weight_decay': .01}.items():
            if getattr(args, key) is None:
                setattr(args, key, default)
    if args.lr is None:
        args.lr = {'fedavg_vlm': 2e-5, 'fedsalora_vlm': 0.005,
                   'fedpego_vlm': 5e-4, 'promptfl_vlm': 1e-3, 'fedpgp_vlm': 1e-3,
                   'trip_vlm': 5e-4, 'feddat_vlm': 1e-4, 'c2a_vlm': 3e-4,
                   'fedsdaf_vlm': 1e-3, 'selectivelayer_vlm': .01, 'subflot_vlm': .01}.get(args.alg, 2e-4)
    is_fedlora = args.alg == 'fedavglora_vlm'
    is_fedsa = args.alg == 'fedsalora_vlm'
    is_pego = args.alg == 'fedpego_vlm'
    is_prompt = args.alg == 'promptfl_vlm'
    is_pgp = args.alg == 'fedpgp_vlm'
    is_trip = args.alg == 'trip_vlm'
    is_dat = args.alg == 'feddat_vlm'
    is_c2a = args.alg == 'c2a_vlm'
    is_sdaf = args.alg == 'fedsdaf_vlm'
    is_selective = args.alg == 'selectivelayer_vlm'
    is_subflot = args.alg == 'subflot_vlm'
    is_spider = args.alg == 'spider_vlm'
    # Other methods fingerprint these legacy, unused fields too. Preserve
    # their values so fixing FedDAT does not invalidate unrelated checkpoints.
    if args.dat_alpha is None:
        args.dat_alpha = 1. if is_dat else .5
    if args.dat_beta is None:
        args.dat_beta = 1. if is_dat else .5
    if args.adapter_size is None and not is_dat and not is_sdaf:
        args.adapter_size = 16 if is_c2a else 64
    if args.lora_r is None:
        args.lora_r = {'fedavglora_vlm': 16, 'fedpego_vlm': 4}.get(args.alg, 8)
    if args.lora_alpha is None:
        args.lora_alpha = {'fedavglora_vlm': 1.0, 'fedpego_vlm': float(args.lora_r)}.get(args.alg, 16.0)
    if args.lora_dropout is None:
        args.lora_dropout = {'fedavglora_vlm': 0.25, 'fedsalora_vlm': 0.05}.get(args.alg, 0.0)
    if args.weight_decay is None:
        args.weight_decay = {'fedavglora_vlm': 0.01, 'promptfl_vlm': 5e-4, 'fedpgp_vlm': 5e-4,
                             'trip_vlm': .01, 'feddat_vlm': .01, 'c2a_vlm': .01,
                             'fedsdaf_vlm': 5e-4}.get(args.alg, 0.0)
    if args.warmup_ratio is None:
        args.warmup_ratio = 0.0 if is_fedlora or is_fedsa or is_pego or is_prompt or is_pgp or is_trip or is_c2a or is_sdaf or is_selective or is_subflot or is_spider else 0.03
        if is_dat:
            args.warmup_ratio = .1
    if args.wk_iters != 0:
        p.error('--wk_iters step caps are no longer supported; use --local_epochs 1')
    if args.local_epochs < 1 or args.batch < 1 or args.iters < 1 or args.eval_every < 1:
        p.error('epochs, batch, rounds and eval_every must be positive')
    if args.checkpoint_every < 1:
        p.error('--checkpoint_every must be positive')
    if args.min_delta < 0 or args.patience < 0 or args.min_train_rounds < 0:
        p.error('early-stopping settings must be non-negative')
    if args.alg in ('fedavg_vlm', 'fedavglora_vlm', 'fedpego_vlm', 'spider_vlm') or matched_fedsa:
        if args.local_epochs != 1:
            p.error('FedAvg benchmark requires --local_epochs 1')
        if not (0 <= args.warmup_ratio < 1):
            p.error('--warmup_ratio must be in [0, 1)')
        if not (0 <= args.adam_beta1 < 1 and 0 <= args.adam_beta2 < 1):
            p.error('AdamW betas must be in [0, 1)')
        if not (np.isfinite(args.adam_epsilon) and args.adam_epsilon > 0
                and np.isfinite(args.lr) and args.lr > 0
                and np.isfinite(args.weight_decay) and args.weight_decay >= 0):
            p.error('FedAvg learning rate/epsilon must be positive and weight decay non-negative')
    if is_fedlora or matched_fedsa:
        if (args.lora_r < 1 or not np.isfinite(args.lora_alpha) or args.lora_alpha <= 0
                or not 0 <= args.lora_dropout < 1
                or not 0 <= args.lora_eta_min <= args.lr):
            p.error('Invalid FedAvg+LoRA rank, alpha, dropout or minimum learning rate')
        if args.warmup_ratio != 0:
            p.error('FedAvg+LoRA uses the specified CLIP-LoRA recipe without warmup')
    if is_fedsa:
        if args.local_epochs != 1:
            p.error('FedSA-LoRA benchmark requires --local_epochs 1')
        if (args.lora_r < 1 or not np.isfinite(args.lora_alpha) or args.lora_alpha <= 0
                or not 0 <= args.lora_dropout < 1
                or not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0):
            p.error('Invalid FedSA-LoRA rank, alpha, dropout, learning rate or weight decay')
        if args.warmup_ratio != 0:
            p.error('FedSA-LoRA recipes do not use warmup')
    if is_pego:
        if (args.lora_r < 1 or args.pego_groups < 1 or args.pego_chunk_rows < 1
                or not np.isfinite(args.pego_lambda) or args.pego_lambda < 0):
            p.error('PEGO requires positive rank/groups/chunk rows and a nonnegative finite lambda')
        if args.lora_alpha != args.lora_r or args.lora_dropout != 0 or args.warmup_ratio != 0:
            p.error('PEGO uses unit scaling (alpha=r), no dropout, and no warmup')
    if is_prompt:
        if args.local_epochs != 1 or args.n_prompt < 1:
            p.error('PromptFL requires one complete local epoch and positive n_prompt')
        if (not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.prompt_warmup_lr) or args.prompt_warmup_lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0):
            p.error('Invalid PromptFL learning rate, warmup rate or weight decay')
        if args.warmup_ratio != 0:
            p.error('PromptFL uses one constant warmup epoch, not a warmup ratio')
    if is_pgp:
        if args.local_epochs != 1 or args.n_prompt < 1 or args.fedpgp_rank < 1:
            p.error('FedPGP requires one local epoch and positive prompt dimensions')
        if (not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0
                or not np.isfinite(args.fedpgp_mu) or args.fedpgp_mu < 0
                or not np.isfinite(args.fedpgp_temp) or args.fedpgp_temp <= 0):
            p.error('Invalid FedPGP learning rate, decay, mu or temperature')
        if args.warmup_ratio != 0:
            p.error('FedPGP uses the official PLOT config with no warmup and gamma=1')
    if is_trip:
        if (args.local_epochs != 1 or args.trip_experts < 1 or args.n_prompt < 1
                or args.n_prompt % args.trip_experts):
            p.error('TRIP requires one local epoch and n_prompt divisible by trip_experts')
        if (not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0
                or not np.isfinite(args.trip_anchor) or args.trip_anchor < 0
                or not 0 < args.trip_gamma <= 1
                or any(not np.isfinite(c) or c < 1 for c in (args.trip_capacity_train, args.trip_capacity_infer))
                or args.trip_cluster_iters < 1 or args.trip_cache_size < 0
                or args.trip_cpu_threads < 1 or args.trip_loss_chunk_tokens < 1):
            p.error('Invalid TRIP optimizer, routing or loss settings')
        if args.warmup_ratio != 0:
            p.error('TRIP published training loop uses no warmup')
    if is_dat:
        if (args.local_epochs != 1 or args.dat_reduction_factor < 1 or args.dat_schedule_epochs < 1
                or (args.adapter_size is not None and args.adapter_size < 1)):
            p.error('FedDAT requires one local epoch and positive adapter/scheduler dimensions')
        if (not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0
                or not 0 <= args.warmup_ratio < 1
                or not np.isfinite(args.dat_temperature) or args.dat_temperature <= 0
                or any(not np.isfinite(v) or v < 0 for v in (args.dat_alpha, args.dat_beta))):
            p.error('Invalid FedDAT learning rate, decay, warmup, temperature or KL coefficient')
    if is_c2a:
        if (args.local_epochs != 1 or args.adapter_size < 1 or args.c2a_task_dim < 1 or args.c2a_con_dim < 1):
            p.error('C2A requires one local epoch and positive adapter/hypernetwork dimensions')
        if (not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0 or args.warmup_ratio != 0):
            p.error('C2A requires positive lr, nonnegative decay and no warmup/scheduler')
    if is_sdaf:
        if (args.local_epochs != 1 or (args.adapter_size is not None and args.adapter_size < 1)
                or not np.isfinite(args.lr) or args.lr <= 0
                or not np.isfinite(args.weight_decay) or args.weight_decay < 0
                or args.warmup_ratio != 0):
            p.error('FedSDAF requires one local epoch, positive width/lr, nonnegative decay and no warmup')
    if is_selective:
        if (args.local_epochs != 1 or args.sel_layers < 1
                or (args.sel_client_budgets is not None and any(k < 1 for k in args.sel_client_budgets))
                or args.sel_gap == 0 or args.sel_gap < -1 or args.sel_batch == 0 or args.sel_batch < -1
                or not np.isfinite(args.sel_balance) or args.sel_balance < 0
                or not 0 < args.sel_lr_decay <= 1 or args.sel_lr_decay_step < 1
                or not np.isfinite(args.lr) or args.lr <= 0
                or args.weight_decay != 0 or args.warmup_ratio != 0):
            p.error('Invalid Selective Layer FT budget/probe/lr settings; source SGD uses no decay or warmup')
    if is_spider:
        if (args.spider_layers < 1 or not np.isfinite(args.spider_projector_lr)
                or args.spider_projector_lr <= 0 or not np.isfinite(args.spider_max_grad_norm)
                or args.spider_max_grad_norm <= 0):
            p.error('Invalid SPIDER layer count, projector learning rate or gradient clipping')
    if is_subflot:
        ratios = args.subflot_client_budgets or [args.subflot_budget_ratio]
        if (args.local_epochs != 1 or args.subflot_mlp_groups < 1
                or any(not np.isfinite(r) or not 0 < r < 1 for r in ratios)
                or not np.isfinite(args.subflot_mu) or args.subflot_mu < 0
                or not 0 <= args.subflot_mix_ratio <= 1 or not 0 < args.subflot_lr_decay <= 1
                or not np.isfinite(args.lr) or args.lr <= 0
                or args.weight_decay != 0 or args.warmup_ratio != 0):
            p.error('Invalid SubFLOT budget/SAR/SGD settings; source has no weight decay or warmup')
    return args


def main():
    args = parse_args()

    # ── setup ──────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)

    args.n_clients = N_VLM_CLIENTS

    if args.alg == 'fedpego_vlm':
        ckpt_name = f'{args.alg}_g{args.pego_groups}_r{args.lora_r}_seed{args.seed}.pth'
    elif args.alg == 'trip_vlm':
        ckpt_name = f'{args.alg}_m{args.trip_experts}_n{args.n_prompt // args.trip_experts}_seed{args.seed}.pth'
    elif args.alg == 'fedpgp_vlm':
        ckpt_name = f'{args.alg}_n{args.n_prompt}_b{args.fedpgp_rank}_seed{args.seed}.pth'
    elif args.alg == 'promptfl_vlm':
        ckpt_name = f'{args.alg}_n{args.n_prompt}_seed{args.seed}.pth'
    elif args.alg == 'fedavg_vlm':
        ckpt_name = f'{args.alg}_seed{args.seed}.pth'
    elif args.alg == 'feddat_vlm':
        width_tag = f'rf{args.dat_reduction_factor}' if args.adapter_size is None else f'a{args.adapter_size}'
        ckpt_name = f'{args.alg}_{width_tag}_seed{args.seed}.pth'
    elif args.alg == 'c2a_vlm':
        ckpt_name = f'{args.alg}_r{args.adapter_size}_t{args.c2a_task_dim}_s{args.c2a_con_dim}_seed{args.seed}.pth'
    elif args.alg == 'fedsdaf_vlm':
        width_tag = 'rf4' if args.adapter_size is None else f'a{args.adapter_size}'
        ckpt_name = f'{args.alg}_{width_tag}_seed{args.seed}.pth'
    elif args.alg == 'spider_vlm':
        ckpt_name = f'{args.alg}_last{args.spider_layers}_seed{args.seed}.pth'
    elif args.alg == 'subflot_vlm':
        budget_tag = '-'.join(f'{r:g}' for r in args.subflot_client_budgets) if args.subflot_client_budgets else f'{args.subflot_budget_ratio:g}'
        ckpt_name = f'{args.alg}_budget{budget_tag}_seed{args.seed}.pth'
    elif args.alg == 'selectivelayer_vlm':
        budget_tag = '-'.join(map(str, args.sel_client_budgets)) if args.sel_client_budgets else str(args.sel_layers)
        ckpt_name = f'{args.alg}_k{budget_tag}_lambda{args.sel_balance:g}_seed{args.seed}.pth'
    else:
        ckpt_name = f'{args.alg}_r{args.lora_r}_seed{args.seed}.pth'
    save_path = os.path.join(args.save_path, ckpt_name)

    print('=' * 70)
    print(f'Algorithm : {args.alg}')
    print(f'Model     : {args.model_name}')
    print(f'Rounds    : {args.iters}   LR: {args.lr}')
    if args.alg == 'trip_vlm':
        print(f'Prompt bank: {args.trip_experts} experts x {args.n_prompt // args.trip_experts} tokens')
    elif args.alg in ('promptfl_vlm', 'fedpgp_vlm'):
        print(f'n_prompt  : {args.n_prompt}')
    elif args.alg == 'fedavg_vlm':
        print('Full FT   : CLIP vision + projector + Mistral; BF16, non-quantized')
        print(f'Optimizer : AdamW; warmup={args.warmup_ratio}, cosine decay')
    elif args.alg == 'feddat_vlm':
        width = args.adapter_size or f'hidden_size/{args.dat_reduction_factor}'
        print(f'adapter_r : {width}  α={args.dat_alpha}  β={args.dat_beta}  T={args.dat_temperature}')
    elif args.alg == 'c2a_vlm':
        print(f'C2A       : generated Adapter r={args.adapter_size}, shared hypernet t={args.c2a_task_dim}, s={args.c2a_con_dim}')
    elif args.alg == 'fedsdaf_vlm':
        print(f'FedSDAF   : dual GELU adapters width={args.adapter_size or "hidden_size/4"}; SCAFFOLD SGD')
    elif args.alg == 'selectivelayer_vlm':
        print(f'Selective : dynamic blocks={args.sel_client_budgets or args.sel_layers}, lambda={args.sel_balance}')
    elif args.alg == 'subflot_vlm':
        print(f'SubFLOT   : structured attention/MLP budgets={args.subflot_client_budgets or args.subflot_budget_ratio}; SAR SGD')
    elif args.alg == 'spider_vlm':
        print(f'SPIDER    : last {args.spider_layers} blocks + projector; immutable pretrained anchor')
    else:
        print(f'LoRA r/α  : {args.lora_r} / {args.lora_alpha}')
    print(f'Save path : {save_path}')
    if args.alg == 'fedavglora_vlm':
        from alg.fedavglora_vlm import fedlora_config
        print(f'FedAvg+LoRA recipe: {fedlora_config(args)}')
    elif args.alg == 'fedsalora_vlm':
        from alg.fedsalora_vlm import fedsa_config
        print(f'FedSA-LoRA-LLaVA recipe: {fedsa_config(args)}')
    elif args.alg == 'fedpego_vlm':
        from alg.fedpego_vlm import pego_config
        print(f'FedAvg+PEGO-LLaVA recipe: {pego_config(args)}')
    elif args.alg == 'promptfl_vlm':
        from alg.promptfl_vlm import promptfl_config
        print(f'PromptFL-LLaVA recipe: {promptfl_config(args)}')
    elif args.alg == 'fedpgp_vlm':
        from alg.fedpgp_vlm import fedpgp_config
        print(f'FedPGP-LLaVA recipe: {fedpgp_config(args)}')
    elif args.alg == 'trip_vlm':
        from alg.trip_vlm import trip_config
        print(f'TRIP-LLaVA recipe: {trip_config(args)}')
    elif args.alg == 'feddat_vlm':
        from alg.feddat_vlm import feddat_config
        print(f'FedDAT-LLaVA recipe: {feddat_config(args)}')
    elif args.alg == 'c2a_vlm':
        from alg.c2a_vlm import c2a_config
        print(f'C2A-LLaVA recipe: {c2a_config(args)}')
    elif args.alg == 'fedsdaf_vlm':
        from alg.fedsdaf_vlm import fedsdaf_config
        print(f'FedSDAF-LLaVA recipe: {fedsdaf_config(args)}')
    elif args.alg == 'selectivelayer_vlm':
        from alg.selectivelayer_vlm import selective_config
        print(f'Selective Layer FT-LLaVA recipe: {selective_config(args)}')
    elif args.alg == 'subflot_vlm':
        from alg.subflot_vlm import subflot_config
        print(f'SubFLOT structured LLaVA recipe: {subflot_config(args)}')
    elif args.alg == 'spider_vlm':
        from alg.spider_vlm import spider_config
        print(f'FedAvg + SPIDER recipe: {spider_config(args)}')
    print('=' * 70)

    # ── data ───────────────────────────────────────────────────────────
    print('\nLoading data…')
    train_loaders, val_loaders, test_loaders = fed_slake_vlm(args)
    args.train_sample_counts = [len(loader.dataset) for loader in train_loaders]
    print(f'VQA-RAD unseen loader: {len(args.unseen_data.dataset)} samples')
    for cid, name in enumerate(CLIENT_NAMES):
        print(f'  C{cid} ({name}): '
              f'train={len(train_loaders[cid].dataset)} '
              f'val={len(val_loaders[cid].dataset)} '
              f'test={len(test_loaders[cid].dataset)}')

    # ── algorithm ──────────────────────────────────────────────────────
    print(f'\nInitialising {args.alg}…')
    AlgClass = get_vlm_algorithm(args.alg)
    algclass = AlgClass(args)

    # ── resume ─────────────────────────────────────────────────────────
    start_iter = 0
    best_val_mean = None
    best_tacc = {i: 0.0 for i in range(args.n_clients)}
    best_no_improve = 0
    best_changed = False

    if args.resume:
        resumed = load_vlm_resume(algclass, save_path)
        if resumed is not None:
            start_iter = resumed['start_iter']
            best_val_mean = resumed.get('best_val_mean')
            best_no_improve = resumed.get('best_no_improve', 0)
            best_tacc = resumed.get('best_tacc', best_tacc)
            print(f'[resume] continuing at round {start_iter + 1}')
        else:
            print('[resume] no checkpoint found, starting fresh')

    metadata = getattr(algclass, 'experiment_metadata', None)
    configuration = metadata() if metadata is not None else {}
    configuration.update({
        'arguments': {key: value for key, value in vars(args).items()
                      if key != 'unseen_data'},
        'metric': 'Normalized Exact-Match Accuracy (EM-ACC)',
        'selection': 'maximum validation (G_val + P_val) / 2; earliest tie',
        'capabilities': 'G/P: macro mean over SLAKE clients; U: VQA-RAD; O=(G+P+U)/3',
        'initial_efficiency': algclass.efficiency_snapshot(),
    })
    with open(save_path.replace('.pth', '_config.json'), 'w') as output:
        json.dump(configuration, output, indent=2, sort_keys=True, allow_nan=False)

    # ── training loop ──────────────────────────────────────────────────
    print(f'\nStarting training (rounds {start_iter + 1} → {args.iters})…')
    stopped_round = start_iter
    for a_iter in range(start_iter, args.iters):
        round_started = time.monotonic()
        print(f'\n─── Round {a_iter + 1}/{args.iters} ───')

        # 每客户端完整遍历一次本地数据；GPU锁保证线程安全。
        client_losses = _parallel_train_round(
            algclass, train_loaders, a_iter,
            args.n_clients, args.local_epochs,
        )
        for cid in range(args.n_clients):
            print(f'  C{cid} (GPU{cid % algclass.n_gpus}) '
                  f'loss: {client_losses.get(cid, float("nan")):.4f}')

        # log per-round mean training loss (for the loss curve)
        _log_train_loss(save_path, a_iter, client_losses, args.n_clients)
        if args.alg == 'fedpego_vlm':
            _log_pego_components(save_path, a_iter, algclass.last_train_components)
        elif args.alg == 'fedpgp_vlm':
            _log_fedpgp_components(save_path, a_iter, algclass.last_train_components)
        elif args.alg == 'trip_vlm':
            _log_trip_components(save_path, a_iter, algclass.last_train_components)
        elif args.alg in ('feddat_vlm', 'fedsdaf_vlm'):
            _log_feddat_components(save_path, a_iter, algclass.last_train_components)

        # Server aggregation
        algclass.server_aggre()
        stopped_round = a_iter + 1
        _plot_loss_curve(save_path, args.alg)
        _record_round_progress(save_path, algclass, stopped_round,
                               time.monotonic() - round_started, 'trained')
        record = getattr(algclass, 'round_record', None)
        if record is not None:
            with open(save_path.replace('.pth', '_algorithm_rounds.jsonl'), 'a') as output:
                output.write(json.dumps(record(), sort_keys=True, allow_nan=False) + '\n')

        # Latest checkpoints have their own cadence; best saves follow validation.
        checkpoint_due = (stopped_round % args.checkpoint_every == 0
                          or stopped_round == args.iters)
        if (a_iter + 1) % args.eval_every == 0 or (a_iter + 1) == args.iters:
            print(f'\n[Eval @ round {a_iter + 1}]')
            (best_val_mean, best_tacc, best_changed,
             best_no_improve, _, should_stop) = evalandprint_vlm(
                args, algclass, train_loaders, val_loaders, test_loaders,
                save_path, best_val_mean, best_tacc, a_iter,
                best_changed, best_no_improve,
                save_latest=checkpoint_due,
            )
            if should_stop:
                print('Early stopping triggered.')
                _record_round_progress(save_path, algclass, stopped_round,
                                       time.monotonic() - round_started, 'early_stopped')
                break
        elif checkpoint_due:
            save_vlm_last_checkpoint(
                algclass, save_path, stopped_round, best_val_mean,
                best_tacc, best_no_improve,
            )
        _record_round_progress(save_path, algclass, stopped_round,
                               time.monotonic() - round_started, 'round_complete')

    # ── load best checkpoint and report final metrics ──────────────────
    _plot_loss_curve(save_path, args.alg)
    if args.alg == 'fedpego_vlm':
        _plot_pego_components(save_path)

    print('\n' + '=' * 70)
    print('Final results from best checkpoint:')
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location='cpu', weights_only=False)
        ag = ckpt.get('A_G', 0.0)
        ap = ckpt.get('A_P', 0.0)
        au = ckpt.get('A_U', 0.0)
        o_bar = ckpt.get('O_bar', 0.0)
        best_round = ckpt.get(
            'best_round', int(ckpt.get('best_epoch', -1)) + 1)
        g_val = ckpt.get('G_val')
        p_val = ckpt.get('P_val')
        x_val = ckpt.get('X_val', ckpt.get('best_val_mean'))
        efficiency = algclass.efficiency_snapshot()
        print(f'Best round: {best_round}')
    else:
        ag = ap = au = o_bar = 0.0
        best_round = 0
        g_val = p_val = x_val = None
        efficiency = algclass.efficiency_snapshot()
        print('(no checkpoint found)')

    print(f'A_G={ag:.4f}  A_P={ap:.4f}  A_U={au:.4f}  O={o_bar:.4f}')
    _write_result(
        args, save_path, ag, ap, au, o_bar, best_round=best_round,
        efficiency=efficiency, g_val=g_val, p_val=p_val, x_val=x_val,
        stopped_round=stopped_round)
    print('=' * 70)


def _parallel_train_round(algclass, train_loaders, a_iter, n_clients, local_epochs=1):
    """并行训练所有客户端，每客户端分配固定 GPU（cid % n_gpus）。

    GPU 锁保证同一张卡不被两个线程同时使用；不同卡真正并行。
    返回 {cid: avg_loss} 字典。
    """
    # Coordinated selection must finish for every source client before any
    # client starts local updates. This hook receives training loaders only.
    prepare = getattr(algclass, 'prepare_round', None)
    if prepare is not None:
        prepare(a_iter, train_loaders)

    def _train_one(cid):
        gpu_id = cid % algclass.n_gpus
        if local_epochs != 1:
            raise ValueError('the VLM benchmark requires exactly one local epoch')
        started = time.monotonic()
        print(f' [train] round={a_iter + 1} client=C{cid} GPU={gpu_id} started', flush=True)
        loss, _ = algclass.client_train(cid, train_loaders[cid], a_iter, gpu_id,
                                        local_steps=None)
        print(f' [train] round={a_iter + 1} client=C{cid} loss={float(loss):.6f} '
              f'elapsed={time.monotonic() - started:.1f}s', flush=True)
        return cid, float(loss)

    results = {}
    if algclass.n_gpus == 1:
        # Full FT shares a single model: deterministic client order, no racing
        # threads competing for the same lock and random-number stream.
        for cid in range(n_clients):
            try:
                _, loss = _train_one(cid)
                results[cid] = loss
            except Exception as exc:
                raise RuntimeError(f'C{cid} training failed; round cannot be aggregated') from exc
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_clients) as ex:
        futures = {ex.submit(_train_one, cid): cid for cid in range(n_clients)}
        for fut in concurrent.futures.as_completed(futures):
            try:
                cid, avg_loss = fut.result()
                results[cid] = avg_loss
            except Exception as e:
                cid = futures[fut]
                raise RuntimeError(f'C{cid} training failed; round cannot be aggregated') from e
    return results


def _record_round_progress(save_path, algclass, round_num, elapsed, stage):
    """Small live record, including efficiency between full evaluations."""
    record = {'round': round_num, 'stage': stage, 'round_elapsed_seconds': elapsed,
              'efficiency': algclass.efficiency_snapshot()}
    path = save_path.replace('.pth', '_progress.json')
    with open(path + '.tmp', 'w') as output:
        json.dump(record, output, indent=2, allow_nan=False)
    os.replace(path + '.tmp', path)
    with open(save_path.replace('.pth', '_progress.jsonl'), 'a') as output:
        output.write(json.dumps(record, allow_nan=False) + '\n')


def _log_train_loss(save_path, a_iter, client_losses, n_clients):
    """Append per-round mean training loss to {alg}..._loss.csv (drives the curve)."""
    import csv as _csv
    vals = [client_losses.get(c, float('nan')) for c in range(n_clients)]
    finite = [v for v in vals if v == v]   # drop NaN
    mean_loss = float(np.mean(finite)) if finite else float('nan')
    loss_csv = save_path.replace('.pth', '_loss.csv')
    write_header = not os.path.exists(loss_csv)
    with open(loss_csv, 'a', newline='') as f:
        w = _csv.writer(f)
        if write_header:
            w.writerow(['round', 'train_loss_mean'] +
                       [f'C{c}_loss' for c in range(n_clients)])
        w.writerow([a_iter + 1, f'{mean_loss:.6f}'] + [f'{v:.6f}' for v in vals])


def _log_pego_components(save_path, a_iter, components):
    import csv
    path = save_path.replace('.pth', '_loss_components.csv')
    columns = ['task_loss', 'preserve_loss', 'diversify_loss',
               'weighted_regularization', 'total_loss']
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['round', 'client', *columns])
        for cid, values in sorted(components.items()):
            writer.writerow([a_iter + 1, cid, *[values[k] for k in columns]])


def _log_fedpgp_components(save_path, a_iter, components):
    import csv
    path = save_path.replace('.pth', '_loss_components.csv')
    columns = ['task_loss', 'contrastive_loss', 'weighted_regularization', 'total_loss']
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['round', 'client', *columns])
        for cid, values in sorted(components.items()):
            writer.writerow([a_iter + 1, cid, *[values[k] for k in columns]])


def _log_trip_components(save_path, a_iter, components):
    import csv
    path = save_path.replace('.pth', '_loss_components.csv')
    columns = ['task_loss', 'anchor_loss', 'weighted_regularization', 'total_loss', 'learning_rate']
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['round', 'client', *columns])
        for cid, values in sorted(components.items()):
            writer.writerow([a_iter + 1, cid, *[values[k] for k in columns]])


def _log_feddat_components(save_path, a_iter, components):
    import csv
    path = save_path.replace('.pth', '_loss_components.csv')
    columns = ['shared_ce', 'shared_kl', 'shared_loss', 'personal_ce', 'personal_kl',
               'personal_loss', 'total_loss', 'ending_lr']
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['round', 'client', *columns])
        for cid, values in sorted(components.items()):
            writer.writerow([a_iter + 1, cid, *[values[k] for k in columns]])


def _plot_pego_components(save_path):
    import csv
    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = save_path.replace('.pth', '_loss_components.csv')
    if not os.path.exists(path):
        return
    by_round = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            by_round[int(row['round'])].append(row)
    rounds = sorted(by_round)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for ax, columns in zip(axes, [('task_loss', 'total_loss'),
                                ('preserve_loss', 'diversify_loss'),
                                ('weighted_regularization',)]):
        for column in columns:
            values = [np.mean([float(row[column]) for row in by_round[r]]) for r in rounds]
            ax.plot(rounds, values, label=column)
        ax.legend()
        ax.grid(alpha=.3)
    axes[-1].set_xlabel('Communication round')
    fig.tight_layout()
    fig.savefig(save_path.replace('.pth', '_loss_components.png'), dpi=160)
    plt.close(fig)


def _plot_loss_curve(save_path, alg):
    """Plot the training-loss CSV beside its checkpoint."""
    loss_csv = save_path.replace('.pth', '_loss.csv')
    if not os.path.exists(loss_csv):
        return
    try:
        import csv as _csv
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rounds, losses = [], []
        with open(loss_csv) as f:
            for row in _csv.DictReader(f):
                try:
                    rounds.append(int(row['round']))
                    losses.append(float(row['train_loss_mean']))
                except (ValueError, KeyError):
                    continue
        if not rounds:
            return
        plt.figure(figsize=(7, 4))
        plt.plot(rounds, losses, marker='o', ms=3, lw=1.3)
        plt.xlabel('Round')
        plt.ylabel('Train loss (mean over clients)')
        plt.title(f'{alg} — training loss')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        png = loss_csv.replace('.csv', '.png')
        plt.savefig(png, dpi=120)
        plt.close()
        print(f'Loss curve saved → {png}')
    except Exception as e:
        print(f'[plot] warn: {e}')


def _format_bytes(n_bytes):
    value = float(n_bytes)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024.0 or unit == 'TiB':
            return f'{value:.2f} {unit}'
        value /= 1024.0


def _format_params(n_params):
    return f'{n_params / 1e6:.2f}M'


def _write_result(args, save_path, ag, ap, au, o_bar, best_round,
                  efficiency, g_val=None, p_val=None, x_val=None, stopped_round=0):
    txt_path = save_path.replace('.pth', '_result.txt')
    trainable = int(efficiency.get('trainable_params', 0))
    total = int(efficiency.get('total_params', 0))
    global_params = int(efficiency.get('global_params', 0))
    private_params = int(efficiency.get('private_params', 0))
    percentage = 100.0 * trainable / total if total else 0.0
    complete = bool(efficiency.get('complete', True))
    peaks = [int(v) for v in efficiency.get('client_peak_memory_bytes', [])]

    with open(txt_path, 'w') as f:
        f.write('Fed-SLAKE VLM Experiment Result\n')
        f.write('=' * 60 + '\n')
        f.write(f'Algorithm : {args.alg}\n')
        f.write(f'Model     : {args.model_name}\n')
        f.write(f'Latest checkpoint interval: {getattr(args, "checkpoint_every", 10)} rounds '
                '(also at completion/early stopping)\n')
        if args.alg == 'fedavg_vlm':
            import json
            from alg.fedavg_vlm import fullft_config
            f.write('Full FT: CLIP vision + projector + full Mistral LLM\n')
            f.write('Full-FT recipe: ' + json.dumps(fullft_config(args), sort_keys=True) + '\n')
        elif args.alg == 'fedavglora_vlm':
            import json
            from alg.fedavglora_vlm import fedlora_config
            f.write('FedAvg+LoRA recipe: ' + json.dumps(fedlora_config(args), sort_keys=True) + '\n')
        elif args.alg == 'fedsalora_vlm':
            import json
            from alg.fedsalora_vlm import fedsa_config
            f.write('FedSA-LoRA-LLaVA recipe: ' + json.dumps(fedsa_config(args), sort_keys=True) + '\n')
        elif args.alg == 'fedpego_vlm':
            import json
            from alg.fedpego_vlm import pego_config
            f.write('FedAvg+PEGO-LLaVA recipe: ' + json.dumps(pego_config(args), sort_keys=True) + '\n')
        elif args.alg == 'promptfl_vlm':
            import json
            from alg.promptfl_vlm import promptfl_config
            f.write('PromptFL-LLaVA recipe: ' + json.dumps(promptfl_config(args), sort_keys=True) + '\n')
        elif args.alg == 'fedpgp_vlm':
            import json
            from alg.fedpgp_vlm import fedpgp_config
            f.write('FedPGP-LLaVA recipe: ' + json.dumps(fedpgp_config(args), sort_keys=True) + '\n')
        elif args.alg == 'trip_vlm':
            import json
            from alg.trip_vlm import trip_config
            f.write('TRIP-LLaVA recipe: ' + json.dumps(trip_config(args), sort_keys=True) + '\n')
        elif args.alg == 'feddat_vlm':
            import json
            from alg.feddat_vlm import feddat_config
            f.write('FedDAT-LLaVA recipe: ' + json.dumps(feddat_config(args), sort_keys=True) + '\n')
        elif args.alg == 'c2a_vlm':
            import json
            from alg.c2a_vlm import c2a_config
            f.write('C2A-LLaVA recipe: ' + json.dumps(c2a_config(args), sort_keys=True) + '\n')
        elif args.alg == 'fedsdaf_vlm':
            import json
            from alg.fedsdaf_vlm import fedsdaf_config
            f.write('FedSDAF-LLaVA recipe: ' + json.dumps(fedsdaf_config(args), sort_keys=True) + '\n')
        elif args.alg == 'selectivelayer_vlm':
            import json
            from alg.selectivelayer_vlm import selective_config
            f.write('Selective Layer FT-LLaVA recipe: ' + json.dumps(selective_config(args), sort_keys=True) + '\n')
        elif args.alg == 'subflot_vlm':
            import json
            from alg.subflot_vlm import subflot_config
            f.write('SubFLOT structured LLaVA recipe: ' + json.dumps(subflot_config(args), sort_keys=True) + '\n')
        elif args.alg == 'spider_vlm':
            import json
            from alg.spider_vlm import spider_config
            f.write('FedAvg + SPIDER recipe: ' + json.dumps(spider_config(args), sort_keys=True) + '\n')
        else:
            f.write(f'LoRA r    : {args.lora_r}\n')
        f.write(f'wk_iters  : {args.wk_iters}\n')
        f.write(f'iters     : {args.iters}\n')
        f.write(f'Seed      : {args.seed}\n')
        f.write(f'Best round: {best_round}\n')
        f.write(f'Actual training rounds: {stopped_round}\n')
        f.write(f'Batch size: {args.batch}\n')
        f.write(f'Local epochs: {getattr(args, "local_epochs", 1)}\n')
        f.write('SLAKE languages: all (English and Chinese); U: fixed VQA-RAD\n')
        f.write('P timing: after aggregation/broadcast, retaining private parameters\n')
        if all(value is not None for value in (g_val, p_val, x_val)):
            f.write(f'G_val     : {g_val:.4f}\n')
            f.write(f'P_val     : {p_val:.4f}\n')
            f.write(f'X_val     : {x_val:.4f}\n')
        f.write('\n')
        f.write(f'A_G (global SLAKE test):   {ag:.4f}\n')
        f.write(f'A_P (personalized SLAKE):  {ap:.4f}\n')
        f.write(f'A_U (unseen VQA-RAD):      {au:.4f}\n')
        f.write(f'O   (overall):             {o_bar:.4f}\n\n')
        f.write(f'Params (trainable):        {_format_params(trainable)} '
                f'({percentage:.2f}%)\n')
        f.write(f'Params (global):           {_format_params(global_params)}\n')
        f.write(f'Params (private/client):   {_format_params(private_params)}\n')
        if complete:
            upload = int(efficiency.get('upload_bytes', 0))
            download = int(efficiency.get('download_bytes', 0))
            communication = int(efficiency.get(
                'communication_bytes', upload + download))
            f.write(f'Comm. upload:              {_format_bytes(upload)}\n')
            f.write(f'Comm. download:            {_format_bytes(download)}\n')
            f.write(f'Comm. total:               {_format_bytes(communication)}\n')
            f.write(f'Comm. evaluation upload:   {_format_bytes(efficiency.get("evaluation_upload_bytes", 0))}\n')
        else:
            f.write('Comm.:                     unavailable (legacy resume)\n')
        peak = int(efficiency.get('peak_memory_bytes', max(peaks, default=0)))
        f.write(f'Memory peak/client max:    {_format_bytes(peak)}\n')
        f.write('Comm. scope: estimated tensor bytes at actual dtype, upload + download '
                'through actual stop; includes FedSA B collection once per evaluation; '
                'excludes initial backbone distribution, centralized evaluation model '
                'dispatch, scalar metrics and transport overhead\n')
        f.write('Memory scope: maximum over clients of training-stage PyTorch peak '
                'allocated memory; excludes generation/evaluation and reserved cache\n')
        if peaks:
            formatted = ', '.join(
                f'C{i}={_format_bytes(value)}' for i, value in enumerate(peaks))
            f.write(f'Memory peak/client:        {formatted}\n')
    print(f'Result saved → {txt_path}')


if __name__ == '__main__':
    main()
