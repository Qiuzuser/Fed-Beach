"""SAM/MedSAM 联邦分割入口：Nuclei 七域留一实验。

协议同 BENCHMARK_PROTOCOL.md（version 3）：
- 每轮每个可见客户端本地训练 1 个 epoch（Ditto 的上传/私有分支各 1 epoch），随后聚合、广播；最多 --iters 轮。
- 新协议按方向选模：G/U方法X=G_val，P方法X=P_val；balanced_val另记(G_val+P_val)/2。
  仅可见validation参与选模和早停；同轮记录测试G/P/U/O。legacy保留历史平衡选模。
- GA 的权重反馈每轮使用可见 validation，不改变上述 X 选模/早停频率。
- X 每次严格新高都保存最佳 checkpoint；只有 X > early_stop_ref + min_delta 时才清零未改善计数，
  计数达到 --patience 且已训满 --min_train_rounds 轮时停止。
- 每 --checkpoint_every 轮覆盖保存最新 checkpoint（*_last.pth，含当时的最佳模型状态），停止时补存；
  --resume 从它续训，并据此重写最佳 checkpoint。
最终结果取验证 X 最大那一轮的测试 G/P/U/O；多折汇总见 tools/sam/summarize_sam.py。
"""
import argparse
import copy
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

from alg.SAM import algs_sam
from datautil.sam.nuclei_split import CLASS_NAMES, CLIENTS, SPLIT_PROTOCOL, DEFAULT_RESULT_DIR, LABEL_PROTOCOL, label_metadata
from datautil.sam.nuclei_sam import get_nuclei_loaders
from datautil.sam.sam_tasks import DEFAULT_CHECKPOINTS, spec_for, model_metadata, identify_checkpoint
from util.common.benchmark_protocol import PROTOCOL_VERSION, update_selection
from util.sam.efficiency import SAMEfficiencyTracker, format_bytes
from util.sam.metrics import evaluate
from util.sam.protocol import (
    LORA_METHODS, OBJECTIVES, is_unified, lora_defaults,
    selection_metric, apply_selection, training_metadata, prompt_defaults,
    adapter_defaults, ALL_ADAPTER_METHODS,
    selective_defaults, ALL_SELECTIVE_METHODS,
    recipe_version, ALL_PROMPT_METHODS, optimizer_defaults,
    FEDSPU_LR_CANDIDATES, FEDAVG_ADAPTER_LR_CANDIDATES,
)

# v2：统一零提示（prompt encoder 三个输入都为 None），冻结 IoU 预测头；v1 的固定 (0,0) 点 checkpoint 不能续训
SAM_PROTOCOL = 'sam_nuclei_loo_v1'
FINGERPRINT_KEYS = ('alg', 'iters', 'batch', 'lr', 'weight_decay', 'eval_every', 'patience',
                    'min_train_rounds', 'min_delta', 'seed', 'smoke', 'num_classes')





def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='SAM/MedSAM segmentation: Nuclei seven-domain LOO')
    parser.add_argument('--alg', default='fedavg_sam',
                        choices=list(algs_sam.ALGORITHMS) + list(algs_sam.COMPARISON_ALGORITHMS)
                                + list(algs_sam.LEGACY_ALGORITHMS))
    parser.add_argument('--recipe', choices=('unified', 'legacy'), default=None,
                        help='Unified: BCE + soft Dice, persistent AdamW and client-step cosine 1e-4 to 1e-6 over 200 epochs; legacy preserves old recipes')
    parser.add_argument('--selection_policy', choices=('objective', 'balanced'), default=None,
                        help='objective: G/U select G_val, P selects P_val; balanced is a separate diagnostic protocol')
    parser.add_argument('--seg_pos_weight', type=float, default=None,
                        help='Compatibility flag: unified requires 1 (unweighted BCE); legacy defaults to 2')
    parser.add_argument('--loss_ablation', choices=('bce_pos2',), default=None,
                        help='Explicit LoRA/PEGO comparison: replace BCE+Dice with BCE(pos_weight=2); '
                             'keep the unified AdamW/cosine recipe and method regularizers')
    parser.add_argument('--dataset', choices=('nuclei',), default='nuclei',
                        help='Use run_sam_benchmark.sh (SAM-B) or run_medsam_benchmark.sh (MedSAM) for seven-domain runs')
    parser.add_argument('--backbone', choices=('sam', 'medsam'), default='sam')
    parser.add_argument('--data_root', default=None)
    parser.add_argument('--split_dir', default=None, help='Nuclei immutable 70/10/20 manifest directory')
    parser.add_argument('--input_normalization', choices=('native', 'sam', 'medsam', 'unit'), default=None,
                        help='Nuclei default: native SAM mean/std or MedSAM image min-max; unit is an explicit legacy normalization')
    parser.add_argument('--validate_only', action='store_true', help='Validate data/checkpoint identity; no training')
    parser.add_argument('--sam_checkpoint', default=None)
    parser.add_argument('--save_path', default=None,
                        help='Nuclei: result/SAM/nuclei_70_10_20/<backbone>/<alg>')
    parser.add_argument('--compact_checkpoints', action='store_true',
                        help='Lossless ZIP compression; last references the sibling complete best checkpoint')
    parser.add_argument('--checkpoint_dir', default=None,
                        help='Optional durable checkpoint directory; logs and result tables stay in save_path')
    parser.add_argument('--unseen_client_id', default='all',
                        help='all; Nuclei 0..6 in FedFMS order')
    parser.add_argument('--iters', type=int, default=200, help='最大通信轮数')
    parser.add_argument('--batch', type=int, default=4, help='每客户端训练 batch')
    parser.add_argument('--eval_batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=None, help='默认取方法自身配置')
    parser.add_argument('--fedspu_lr_search', action='store_true',
                        help='Explicit single-fold FedSPU comparison at lr=1e-4,5e-5,5e-4,1e-3; other recipe settings stay fixed')
    parser.add_argument('--fedavgadapter_lr_search', action='store_true',
                        help='Explicit single-fold FedAvg-Adapter comparison at initial lr=1e-4,5e-4,1e-3; select by visible G_val')
    parser.add_argument('--weight_decay', type=float, default=None, help='默认取方法自身配置')
    lora = parser.add_argument_group('LoRA 类方法', '默认取方法自身配置，其他方法忽略')
    lora.add_argument('--lora_r', type=int, default=None)
    lora.add_argument('--lora_alpha', type=float, default=None)
    lora.add_argument('--lora_dropout', type=float, default=None)
    lora.add_argument('--warmup_ratio', type=float, default=None, help='线性 warmup 占总本地步数的比例')
    lora.add_argument('--max_grad_norm', type=float, default=None, help='梯度全局范数裁剪阈值')
    lora.add_argument('--pego_groups', type=int, default=None, help='PEGO 每个投影的 LoRA 个数；--lora_r 为每个的秩')
    lora.add_argument('--pego_lambda', type=float, default=None, help='PEGO 正交正则系数（官方 --ld）')
    lora.add_argument('--fedsa_global_head', choices=('none', 'mean', 'val_select'), default=None,
                      help='Unified mask0 has no head (none); mean/val_select are legacy-only')
    prompt = parser.add_argument_group('Prompt 类方法', '默认取方法自身配置，其他方法忽略')
    prompt.add_argument('--prompt_optimizer', choices=('adam_constant', 'adamw_cosine'), default=None,
                        help='All unified Prompt methods default to AdamW lr=1e-4/wd=0.1, '
                             'cosine to 1e-6; adam_constant is an explicit historical comparison')
    prompt.add_argument('--prompt_tokens', type=int, default=None,
                        help='编码器每层有效提示数；统一TRIP为每专家长度，legacy TRIP为专家库总长度')
    prompt.add_argument('--decoder_prompt_tokens', type=int, default=None,
                        help='解码器有效提示数；统一TRIP为每专家长度，legacy TRIP为专家库总长度')
    prompt.add_argument('--prompt_dropout', type=float, default=None, help='编码器 prompt 的 dropout')
    prompt.add_argument('--warmup_rounds', type=int, default=None, help='学习率线性 warmup 的轮数（每轮 1 个本地 epoch）')
    prompt.add_argument('--pgp_rank', type=int, default=None, help='FedPGP 私有低秩项 U V 的秩（官方 bottleneck）')
    prompt.add_argument('--pgp_mu', type=float, default=None, help='FedPGP 对比项系数')
    prompt.add_argument('--pgp_temp', type=float, default=None, help='FedPGP 对比项温度')
    prompt.add_argument('--trip_experts', type=int, default=None, help='TRIP 每组 prompt 的专家数')
    prompt.add_argument('--trip_alpha', type=float, default=None, help='TRIP 去偏项系数（官方 alpha）')
    prompt.add_argument('--trip_gamma', type=float, default=None, help='TRIP 学习率每轮衰减系数：第 r 轮为 lr×gamma^r')
    prompt.add_argument('--trip_capacity_train', type=float, default=None, help='TRIP 训练时的聚类容量系数')
    prompt.add_argument('--trip_capacity_infer', type=float, default=None, help='TRIP 推理时的聚类容量系数')
    adapter = parser.add_argument_group('Adapter 类方法', 'unified统一持久Adam；legacy保留源码配方')
    adapter.add_argument('--adapter_mlp_ratio', type=float, default=None, help='瓶颈宽度 / 输入维度，默认 0.25')
    adapter.add_argument('--adapter_scale', type=float, default=None, help='MLP 并行 Adapter 的缩放，默认 0.5')
    adapter.add_argument('--adapter_pos_weight', type=float, default=None, help='历史 BCE 正类权重；unified 固定为 1')
    adapter.add_argument('--sdaf_kd_weight', type=float, default=None, help='FedSDAF bidirectional Bernoulli KL coefficient, fixed at 1')
    adapter.add_argument('--sdaf_temperature', type=float, default=None, help='FedSDAF distillation temperature, fixed at 1')
    adapter.add_argument('--sdaf_heads', type=int, default=None, help='FedSDAF private knowledge interaction heads, fixed at 8')
    selective = parser.add_argument_group('Selective', 'FedLastK / FedSPU / FedSPIDER；统一持久AdamW，原生mask0')
    selective.add_argument('--lastk_encoder_k', type=int, default=None, choices=range(1, 13),
                           help='FedLastK编码器末尾Block数；统一配置固定为6')
    selective.add_argument('--lastk_decoder_k', type=int, default=None, choices=range(1, 3),
                           help='FedLastK解码器Two-Way Block数；统一配置固定为2，完整neck同时训练')
    selective.add_argument('--lateft_last_k', type=int, default=None, choices=range(1, 13),
                           help='训练最后 K 个完整图像编码器 blocks，默认 6')
    selective.add_argument('--lateft_pos_weight', type=float, default=None,
                           help='历史 FedFMS BCE 正类权重；unified 固定为 1')
    selective.add_argument('--spu_target_fraction', type=float, default=None,
                           help='FedSPU编码器活动标量参数目标比例；自动校准神经元比例，默认0.5')
    selective.add_argument('--gps_k', type=int, default=None,
                           help='GPS每个输出神经元保留的输入连接数；官方SAM默认1，掩码固定')
    fedcac = parser.add_argument_group('FedCAC', 'Fling CIFAR-10 配置，关键参数协作仅在Late FT训练范围内')
    fedcac.add_argument('--fedcac_tau', type=float, default=None, help='逐张量关键参数比例，默认 0.5')
    fedcac.add_argument('--fedcac_beta', type=int, default=None, help='协作阈值日程参数，默认 100')
    fedcac.add_argument('--fedcac_momentum', type=float, default=None, help='SGD动量，默认 0.9，每轮重建')
    fedomg = parser.add_argument_group('FedOMG', 'PACS域泛化源码配置；服务器仅优化客户端更新组合系数')
    fedomg.add_argument('--omg_global_lr', type=float, default=None, help='服务器更新学习率，源码默认 0.5')
    fedomg.add_argument('--omg_c', type=float, default=None, help='OMG搜索半径，默认 0.5')
    fedomg.add_argument('--omg_momentum', type=float, default=None, help='客户端SGD动量，默认 0.9，跨轮保留')
    fedomg.add_argument('--omg_lr_decay_at', type=float, default=None, help='StepLR衰减位置占最大轮数比例，默认 0.8')
    fedomg.add_argument('--omg_lr_gamma', type=float, default=None, help='StepLR衰减倍数，默认 0.1')
    ditto = parser.add_argument_group('Ditto', 'Independent Adapter or Prompt branches; squared L2 to round-start global')
    ditto.add_argument('--ditto_lambda', type=float, default=None,
                       help='Default 1 from original Ditto run scripts; fixed before training and fingerprinted')
    ga = parser.add_argument_group('FedDG-GA', '官方 FedAvg+GA 配方，validation Dice 替代分类 accuracy')
    ga.add_argument('--ga_momentum', type=float, default=None)
    ga.add_argument('--ga_step_size', type=float, default=None)
    ga.add_argument('--ga_lr_decay_at', type=float, default=None, help='StepLR 衰减所在总本地 epoch 比例')
    ga.add_argument('--ga_lr_gamma', type=float, default=None)
    parser.add_argument('--eval_every', type=int, default=None)
    parser.add_argument('--checkpoint_every', type=int, default=10)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--min_train_rounds', type=int, default=50)
    parser.add_argument('--min_delta', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='从 *_last.pth 续训（配置须一致）')
    parser.add_argument('--smoke', action='store_true', help='短流程测试：每个划分最多取 --smoke_samples 张图')
    parser.add_argument('--smoke_samples', type=int, default=8, help='Samples per split when --smoke is enabled')
    args = parser.parse_args(argv)

    if args.recipe is None:
        args.recipe = 'legacy' if args.alg in algs_sam.LEGACY_ALGORITHMS else 'unified'
    if args.prompt_optimizer is not None and (args.alg not in ALL_PROMPT_METHODS or not is_unified(args)):
        parser.error('--prompt_optimizer applies only to unified Prompt methods')
    if is_unified(args) and args.alg in ALL_PROMPT_METHODS and args.prompt_optimizer is None:
        args.prompt_optimizer = 'adamw_cosine'
    if args.loss_ablation and (not is_unified(args)
                               or args.alg not in ('fedavglora_sam', 'fedpego_sam')):
        parser.error('--loss_ablation supports unified fedavglora_sam/fedpego_sam only')
    if args.seg_pos_weight is None:
        args.seg_pos_weight = 2. if args.loss_ablation else 1. if is_unified(args) else 2.
    if is_unified(args):
        for key in ('seg_pos_weight', 'adapter_pos_weight', 'lateft_pos_weight'):
            expected = 2. if key == 'seg_pos_weight' and args.loss_ablation else 1.
            if getattr(args, key) not in (None, expected):
                parser.error(f'Unified SAM requires unweighted BCE + soft Dice unless an explicit '
                             f'loss ablation is selected; --{key} must be {expected:g}')
    if args.selection_policy is None:
        args.selection_policy = 'objective' if is_unified(args) else 'balanced'
    if args.fedspu_lr_search:
        if (args.alg != 'fedspu_sam' or not is_unified(args) or args.selection_policy != 'objective'
                or args.unseen_client_id == 'all' or args.loss_ablation):
            parser.error('--fedspu_lr_search requires unified FedSPU, one held-out fold and objective selection')
        if args.lr is not None and args.lr not in FEDSPU_LR_CANDIDATES:
            parser.error('FedSPU search learning rates are exactly 1e-4, 5e-5, 5e-4 and 1e-3')
    if args.fedavgadapter_lr_search:
        if (args.alg != 'fedavgadapter_sam' or not is_unified(args)
                or args.selection_policy != 'objective' or args.unseen_client_id == 'all'
                or args.loss_ablation or args.fedspu_lr_search):
            parser.error('--fedavgadapter_lr_search requires unified FedAvg-Adapter, one held-out fold and G_val selection')
        if args.lr is not None and args.lr not in FEDAVG_ADAPTER_LR_CANDIDATES:
            parser.error('FedAvg-Adapter search learning rates are exactly 1e-4, 5e-4 and 1e-3')
    if is_unified(args) and args.alg == 'FedSAv2':
        parser.error('FedSAv2 is a historical recipe; use fedsalora_sam for the unified LoRA framework')
    if args.alg == 'fedspu_sam' and not is_unified(args):
        parser.error('FedSPU-SAM is implemented under --recipe unified')
    if args.alg == 'fedavggps_sam' and not is_unified(args):
        parser.error('GPS-SAM is implemented under --recipe unified')
    if args.alg in ('fedlastk_sam', 'fedspider_sam') and not is_unified(args):
        parser.error('FedLastK/FedSPIDER-SAM requires --recipe unified')
    if args.alg in ('fedlastk_sam', 'fedspider_sam') and args.selection_policy != 'objective':
        parser.error('FedLastK/FedSPIDER-SAM selects checkpoints by visible G_val')
    if args.compact_checkpoints and not is_unified(args):
        parser.error('--compact_checkpoints requires the unified recipe')
    if args.alg in ('ditto_sam', 'ditto_prompt_sam') and not is_unified(args):
        parser.error('Ditto-SAM requires --recipe unified')
    if args.alg == 'fedsdaf_sam' and (not is_unified(args) or args.selection_policy != 'objective'):
        parser.error('FedSDAF-SAM requires unified training and visible G_val selection')
    spec = spec_for(args)
    args.num_classes = len(spec['classes'])
    args.data_root = args.data_root or spec['root']
    args.sam_checkpoint = args.sam_checkpoint or DEFAULT_CHECKPOINTS[args.backbone]
    if args.input_normalization is None:
        args.input_normalization = 'native' if is_unified(args) or args.dataset == 'nuclei' or args.backbone == 'medsam' else 'unit'
    if args.input_normalization == 'native':
        args.input_normalization = args.backbone
    if args.eval_every is None:
        args.eval_every = 1 if is_unified(args) or args.dataset == 'nuclei' else 5
    if args.patience is None:
        args.patience = 40 if is_unified(args) or args.dataset == 'nuclei' else 8
    defaults = dict(algs_sam.get_algorithm_class(args.alg).default_hparams)
    if is_unified(args):
        defaults.update(optimizer_defaults(args))
        defaults.update(lora_defaults(args.alg))
        defaults.update(prompt_defaults(args.alg, args.prompt_optimizer))
        defaults.update(adapter_defaults(args.alg))
        defaults.update(selective_defaults(args.alg))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if is_unified(args):
        if any(getattr(args, key) != value for key, value in optimizer_defaults(args).items()):
            parser.error('Unified SAM fixes lr/weight_decay according to the selected optimizer profile')
    if is_unified(args) and args.alg in LORA_METHODS:
        differing = {key: getattr(args, key) for key, value in lora_defaults(args.alg).items()
                     if getattr(args, key) != value}
        if differing:
            parser.error(f'Unified LoRA recipe is fixed; incompatible values: {differing}')
    if is_unified(args) and args.alg in ALL_PROMPT_METHODS:
        differing = {key: getattr(args, key) for key, value in prompt_defaults(args.alg, args.prompt_optimizer).items()
                     if key != 'ditto_lambda'
                     if getattr(args, key) != value}
        if differing:
            parser.error(f'Unified Prompt recipe is fixed; incompatible values: {differing}')
    if is_unified(args) and args.alg in ALL_ADAPTER_METHODS:
        differing = {key: getattr(args, key) for key, value in adapter_defaults(args.alg).items()
                     if not (args.fedavgadapter_lr_search and key == 'lr')
                     if getattr(args, key) != value}
        if differing:
            parser.error(f'Unified Adapter recipe is fixed; incompatible values: {differing}')
    if is_unified(args) and args.alg in ALL_SELECTIVE_METHODS:
        differing = {key: getattr(args, key) for key, value in selective_defaults(args.alg).items()
                     if not (args.fedspu_lr_search and key == 'lr')
                     if getattr(args, key) != value}
        if differing:
            parser.error(f'Unified Selective recipe is fixed; incompatible values: {differing}')
    if args.alg in ('ditto_sam', 'ditto_prompt_sam'):
        if not np.isfinite(args.ditto_lambda) or args.ditto_lambda < 0:
            parser.error('--ditto_lambda must be finite and non-negative')
        if args.iters > 200:
            parser.error('Ditto maximum communication budget is 200 rounds')
        if args.selection_policy != 'objective':
            parser.error('Ditto selects checkpoints by visible P_val')
    if args.alg == 'fedspu_sam':
        allowed_rates = FEDSPU_LR_CANDIDATES if args.fedspu_lr_search else (1e-4,)
        if args.lr not in allowed_rates or args.weight_decay != 0.1:
            parser.error('FedSPU-SAM requires AdamW and weight_decay=0.1; alternate LRs require --fedspu_lr_search')
        if not np.isfinite(args.spu_target_fraction) or not 0 < args.spu_target_fraction <= 1:
            parser.error('--spu_target_fraction must be finite and in (0,1]')
    if args.alg == 'fedavggps_sam':
        if args.lr != 1e-4 or args.weight_decay != 0.1:
            parser.error('GPS-SAM requires AdamW lr=1e-4 and weight_decay=0.1')
        if not 1 <= args.gps_k <= 768:
            parser.error('--gps_k must be in 1..768 for SAM ViT-B input connections')
    if args.save_path is None:
        base = spec['results']
        if is_unified(args):
            base = os.path.join(base, recipe_version(args))
        if args.dataset == 'nuclei' or args.backbone != 'sam':
            base = os.path.join(base, args.backbone)
        args.save_path = os.path.join(base, args.alg)
    if args.unseen_client_id != 'all':
        if not args.unseen_client_id.isdigit() or int(args.unseen_client_id) >= len(spec['clients']):
            parser.error(f'--unseen_client_id must be all or 0..{len(spec["clients"]) - 1}')
    if args.eval_every < 1 or args.checkpoint_every < 1 or args.min_delta < 0:
        parser.error('--eval_every/--checkpoint_every must be positive and --min_delta non-negative')
    if args.iters < 1 or (is_unified(args) and args.iters > 200):
        parser.error('Unified SAM communication budget must be 1..200 rounds')
    if not np.isfinite(args.seg_pos_weight) or args.seg_pos_weight <= 0 or args.smoke_samples < 1:
        parser.error('--seg_pos_weight must be finite/positive and --smoke_samples must be positive')
    return args


def config_keys(args):
    """进入指纹和结果文件的配置项：公共项加方法声明的额外超参数（全参数 FedAvg 没有额外项）。"""
    keys = FINGERPRINT_KEYS + getattr(algs_sam.get_algorithm_class(args.alg), 'fingerprint_keys', ())
    if is_unified(args):
        keys += ('recipe', 'selection_policy', 'seg_pos_weight')
        if getattr(args, 'loss_ablation', None):
            keys += ('loss_ablation',)
        if getattr(args, 'fedspu_lr_search', False):
            keys += ('fedspu_lr_search',)
        if getattr(args, 'fedavgadapter_lr_search', False):
            keys += ('fedavgadapter_lr_search',)
        if args.alg == 'fedsalora_sam':
            keys += ('fedsa_global_head',)
    if getattr(args, 'smoke', False) and getattr(args, 'smoke_samples', 8) != 8:
        keys += ('smoke_samples',)
    return keys


def experiment_fingerprint(args, unseen):
    spec = spec_for(args)
    config = {key: getattr(args, key) for key in config_keys(args)}
    config.update(protocol_version=PROTOCOL_VERSION, sam_protocol=spec['protocol'],
                  label_protocol=spec['labels']['protocol'],
                  split_protocol=getattr(args, 'dataset_split_protocol', spec['split_protocol']),
                  split_fingerprint=getattr(args, 'dataset_split_fingerprint', None), unseen=unseen,
                  sam_checkpoint=os.path.basename(args.sam_checkpoint))
    config.update(dataset=args.dataset, model=model_metadata(args))
    if is_unified(args) or args.selection_policy != 'balanced':
        config['training_protocol'] = training_metadata(args)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def split_metadata(args):
    return {'protocol': getattr(args, 'dataset_split_protocol', spec_for(args)['split_protocol']),
            'assignments_sha256': getattr(args, 'dataset_split_fingerprint', None),
            'manifest': getattr(args, 'dataset_split_manifest', None),
            'seed': getattr(args, 'dataset_split_seed', 0),
            'level': getattr(args, 'dataset_split_level', 'image'),
            'patient_disjoint': getattr(args, 'dataset_split_patient_disjoint', False),
            'patient_disjoint_clients': getattr(args, 'dataset_split_patient_disjoint_clients', []),
            'limitations': getattr(args, 'dataset_split_limitations', []),
            'labels': spec_for(args)['labels']}


def guard_output_identity(args):
    """Protect separate datasets/backbones even when save_path is overridden."""
    if args.dataset != 'nuclei':
        return
    spec = spec_for(args)
    model = model_metadata(args)
    identity = {'dataset': spec['name'], 'clients': spec['clients'],
                'labels': spec['labels']['protocol'],
                'split_sha256': getattr(args, 'dataset_split_fingerprint', None),
                'backbone': model['backbone'], 'checkpoint_sha256': model['checkpoint_sha256'],
                'input_normalization': model['input_normalization']}
    if is_unified(args) or args.selection_policy != 'balanced':
        identity['training_protocol'] = training_metadata(args)
    if is_unified(args):
        identity['implementation_sha256'] = model['implementation_sha256']
    path = os.path.join(args.save_path, '_benchmark_identity.json')
    import fcntl
    os.makedirs(args.save_path, exist_ok=True)
    # Several fold jobs can start simultaneously in this same method directory.
    with open(path, 'a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        existing = stream.read()
        if existing and json.loads(existing) != identity:
            raise RuntimeError('Output directory was produced by a different configuration '
                               '(dataset, split, backbone, checkpoint or normalization)')
        if not existing:
            json.dump(identity, stream, indent=2)
            stream.flush()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_due(round_num, total_rounds, every):
    return round_num % every == 0 or round_num == total_rounds


def evaluate_round(method, val_loaders, test_loaders, unseen_loader, device):
    """G：全局模型在各可见客户端上；P：广播后各客户端模型在自己的数据上；U：全局模型在留出客户端全部图像上。"""
    preparation = None
    class_names = spec_for(method.args)['classes']
    if hasattr(method, 'prepare_evaluation'):
        preparation = method.prepare_evaluation(val_loaders, device, class_names)
    model = method.global_model()
    g_val = {c: evaluate(model, loader, device, class_names) for c, loader in val_loaders.items()}
    g_test = {c: evaluate(model, loader, device, class_names) for c, loader in test_loaders.items()}
    unseen = evaluate(model, unseen_loader, device, class_names)
    if method.has_private_params:
        p_val = {c: evaluate(method.personal_model(c), loader, device, class_names)
                 for c, loader in val_loaders.items()}
        p_test = {c: evaluate(method.personal_model(c), loader, device, class_names)
                  for c, loader in test_loaders.items()}
    else:
        # 没有私有参数：广播后客户端模型就是全局模型，P 与 G 相同，直接复用
        p_val, p_test = g_val, g_test

    def macro(per_client):
        return float(np.mean([m['dice'] for m in per_client.values()]))

    metrics = {'G_val': macro(g_val), 'P_val': macro(p_val),
               'A_G': macro(g_test), 'A_P': macro(p_test), 'A_U': unseen['dice']}
    metrics['X_val'] = (metrics['G_val'] + metrics['P_val']) / 2
    metrics['O_bar'] = (metrics['A_G'] + metrics['A_P'] + metrics['A_U']) / 3
    metrics['details'] = {'G_val': g_val, 'P_val': p_val, 'G_test': g_test, 'P_test': p_test, 'U': unseen}
    if preparation is not None:
        metrics['evaluation_preparation'] = preparation
    return apply_selection(metrics, method.args)


def save_checkpoint(path, payload):
    if (payload.get('training_protocol', {}).get('checkpoint_storage', {}).get('format')
            == 'torch_zip_deflate_lossless_v1'):
        from util.sam.checkpoint_io import save_deflated_checkpoint
        return save_deflated_checkpoint(path, payload)
    torch.save(payload, path + '.tmp')
    os.replace(path + '.tmp', path)


def append_jsonl(path, record):
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')


def trim_jsonl(path, max_round):
    """只保留 round <= max_round 的记录：续训时去掉最新 checkpoint 之后、将要重跑的轮次，从头训练时清空。"""
    if not os.path.exists(path):
        return
    with open(path) as f:
        kept = [line for line in f if line.strip() and json.loads(line)['round'] <= max_round]
    with open(path, 'w') as f:
        f.writelines(kept)


def write_result(args, prefix, unseen, selection, tracker):
    best = selection['best']
    spec = spec_for(args)
    clients = spec['clients']
    result = {
        'alg': args.alg, 'dataset': spec['name'], 'seed': args.seed,
        'client_names': clients, 'class_names': spec['classes'], 'model': model_metadata(args),
        'training_protocol': training_metadata(args),
        'selection_metric': selection_metric(args), 'selection_score': best['metrics']['X_val'],
        'balanced_val': best['metrics'].get('balanced_val',
                                          (best['metrics']['G_val'] + best['metrics']['P_val']) / 2),
        'unseen_client': unseen, 'unseen_name': clients[unseen],
        'visible_clients': [i for i in range(len(clients)) if i != unseen],
        'best_round': best['round'], 'stopped_round': selection['stopped_round'],
        'stopped_early': selection['stopped_early'],
        **{key: best['metrics'][key] for key in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar')},
        'details_at_best': best['metrics']['details'],
        'efficiency_at_best': best['efficiency'],
        'efficiency_at_stop': tracker.snapshot(),
        'config': {key: getattr(args, key) for key in config_keys(args) + ('eval_batch', 'checkpoint_every')},
        'precision': 'fp32 (no AMP, TF32 disabled)',
        'protocol': {'version': PROTOCOL_VERSION, 'sam': spec['protocol'],
                     'split': getattr(args, 'dataset_split_protocol', spec['split_protocol']),
                     'labels': spec['labels']['protocol']},
        'data_split': split_metadata(args),
    }
    if getattr(args, 'checkpoint_dir', None):
        result['checkpoint_directory'] = os.path.abspath(args.checkpoint_dir)
    if selection.get('personal_best') is not None:
        result['personal_best_diagnostic'] = {
            'selection_metric': 'P_val; auxiliary only, official values use X_val',
            **selection['personal_best'],
        }
    with open(prefix + '_result.json', 'w') as f:
        json.dump(result, f, indent=2)

    at_best, at_stop = result['efficiency_at_best'], result['efficiency_at_stop']
    lines = [
        f'{args.backbone} {spec["name"]} leave-one-out: {args.alg}, unseen {unseen} ({clients[unseen]}), seed {args.seed}',
        f'Best round (max validation {selection_metric(args)}): {best["round"]}; actual rounds: {selection["stopped_round"]}'
        f'{" (early stopped)" if selection["stopped_early"] else ""}',
        'Validation: ' + ', '.join(f'{k}={result[k]:.4f}' for k in ('G_val', 'P_val', 'X_val')),
        'Test at best round: ' + ', '.join(f'{k}={result[k]:.4f}' for k in ('A_G', 'A_P', 'A_U', 'O_bar')),
        f'Params: {at_stop["params"]} trainable ({at_stop["trainable_params"]} / '
        f'{at_stop["reference_params"]} original SAM parameters)',
        f'Comm. through best round: {format_bytes(at_best["comm_bytes"])}; '
        f'through stop: {format_bytes(at_stop["comm_bytes"])}',
        f'Memory (max client {"training/selection" if at_stop.get("selection_recorded") else "training"} '
        f'peak allocated): {format_bytes(at_stop["peak_cuda_bytes"])}',
        f'Metric: Dice at sigmoid 0.5, mean over images then {spec["classes"]}; G/P macro-averaged over visible clients',
    ]
    if 'parameter_breakdown' in at_stop:
        split = at_stop['parameter_breakdown']
        lines.append(f'Per client: shared={split["shared_global_parameters"]}, '
                     f'private={split["private_parameters_per_client"]}, '
                     f'total={split["client_total_trainable_parameters"]}; '
                     f'inference={split["inference_trainable_parameters"]}')
    with open(prefix + '_result.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def run_single_experiment(args, unseen):
    spec = spec_for(args)
    clients, class_names = spec['clients'], spec['classes']
    print('=' * 80 + f'\nUnseen client {unseen} ({clients[unseen]})\n' + '=' * 80, flush=True)
    # FP32 微调：不用 AMP/BF16，也关掉 TF32，矩阵乘法和卷积都按完整 FP32 计算
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    seed_everything(args.seed)
    device = torch.device(args.device)
    get_loaders = get_nuclei_loaders
    train_loaders, val_loaders, test_loaders, unseen_loader = get_loaders(args, unseen)
    if args.dataset == 'nuclei' or args.backbone == 'medsam':
        identify_checkpoint(args)
    print(f'Label task: {spec["labels"]["protocol"]}; channels={class_names}; '
          f'model={model_metadata(args)}', flush=True)
    print(f'Training protocol: {training_metadata(args)}', flush=True)
    visible = list(train_loaders)
    print('Train/val/test sizes: ' + '; '.join(
        f'{clients[c]} {len(train_loaders[c].dataset)}/{len(val_loaders[c].dataset)}/'
        f'{len(test_loaders[c].dataset)}' for c in visible)
        + f'; unseen {clients[unseen]} {len(unseen_loader.dataset)}', flush=True)
    if args.validate_only:
        print(json.dumps({'model': model_metadata(args), 'data_split': split_metadata(args),
                          'training_protocol': training_metadata(args),
                          'visible_clients': visible, 'unseen': unseen}, indent=2, ensure_ascii=False))
        return
    guard_output_identity(args)

    method_class = algs_sam.get_algorithm_class(args.alg)
    method = method_class(args, {c: len(train_loaders[c].dataset) for c in visible})
    tracker = SAMEfficiencyTracker(method.model, visible, method.model.reference_params,
                                   client_parameter_copies=getattr(method, 'client_parameter_copies', 1),
                                   parameter_activity=getattr(method, 'parameter_activity', None),
                                   branch_activity=getattr(method, 'branch_activity', None))
    hparams = ', '.join(f'{key}={getattr(args, key)}' for key in type(method).default_hparams)
    print(f'Params: {tracker.snapshot()["params"]}; {hparams}, batch={args.batch}', flush=True)

    os.makedirs(args.save_path, exist_ok=True)
    prefix = os.path.join(args.save_path, f'{args.alg}_unseen{unseen}_seed{args.seed}')
    checkpoint_dir = getattr(args, 'checkpoint_dir', None) or args.save_path
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_prefix = os.path.join(checkpoint_dir, os.path.basename(prefix))
    fingerprint = experiment_fingerprint(args, unseen)
    selection = {'best_x_val': None, 'early_stop_ref': None, 'bad_evaluations': 0,
                 'best': None, 'stopped_round': None, 'stopped_early': False,
                 'selection_metric': selection_metric(args)}
    best_state = None
    best_runtime = None
    save_personal = bool(getattr(method, 'save_personal_best', False))
    personal_best_state = None
    if save_personal:
        selection['personal_best'] = None
    start_round = 0

    def save_best():
        save_checkpoint(checkpoint_prefix + '.pth', {
            'protocol_version': PROTOCOL_VERSION, 'experiment_fingerprint': fingerprint,
            'data_split': split_metadata(args),
            'model': model_metadata(args),
            'training_protocol': training_metadata(args),
            'round': selection['best']['round'], 'method': best_state, 'best': selection['best'],
            **(best_runtime or {})})

    def capture_rng():
        return {'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                'numpy': np.random.get_state(), 'python': random.getstate(),
                'train_loaders': {c: loader.generator.get_state() for c, loader in train_loaders.items()}}

    def save_personal_best():
        save_checkpoint(checkpoint_prefix + '_bestP.pth', {
            'protocol_version': PROTOCOL_VERSION, 'experiment_fingerprint': fingerprint,
            'data_split': split_metadata(args),
            'model': model_metadata(args),
            'training_protocol': training_metadata(args),
            'selection_metric': 'P_val (auxiliary, not the official X-selected result)',
            'round': selection['personal_best']['round'], 'method': personal_best_state,
            'best': selection['personal_best']})

    resume_candidates = []
    if args.resume:
        for path in (checkpoint_prefix + '_last.pth', checkpoint_prefix + '.pth'):
            if os.path.exists(path):
                saved = torch.load(path, map_location='cpu', weights_only=False)
                if path.endswith('_last.pth') or all(k in saved for k in ('rng', 'selection', 'efficiency')):
                    resume_candidates.append((saved['round'], path.endswith('_last.pth'), saved))
    if resume_candidates:
        _, latest, ckpt = max(resume_candidates, key=lambda item: item[:2])
        if ckpt.get('experiment_fingerprint') != fingerprint:
            raise RuntimeError(f'{checkpoint_prefix}_last.pth was produced by a different configuration')
        method.load_state_dict(ckpt['method'])
        tracker.load_state_dict(ckpt['efficiency'])
        selection = ckpt['selection']
        if latest and 'best_checkpoint_reference' in ckpt:
            reference = ckpt['best_checkpoint_reference']
            best_checkpoint = torch.load(checkpoint_prefix + '.pth', map_location='cpu', weights_only=False)
            if (best_checkpoint['experiment_fingerprint'] != fingerprint
                    or best_checkpoint['round'] != reference['round']
                    or reference['round'] != selection['best']['round']):
                raise ValueError('Last checkpoint is missing its matching complete best checkpoint')
            best_state = best_checkpoint['method']
        else:
            best_state = ckpt['best_state'] if latest else copy.deepcopy(ckpt['method'])
        best_runtime = ckpt.get('best_runtime') if latest else {
            k: copy.deepcopy(ckpt[k]) for k in ('rng', 'selection', 'efficiency')}
        if save_personal:
            personal_best_state = ckpt.get('personal_best_state')
        start_round = ckpt['round']
        torch.set_rng_state(ckpt['rng']['torch'])
        if device.type == 'cuda' and ckpt['rng'].get('cuda') is not None:
            torch.cuda.set_rng_state(ckpt['rng']['cuda'], device=device)
        np.random.set_state(ckpt['rng']['numpy'])
        random.setstate(ckpt['rng']['python'])
        for c, state in ckpt['rng'].get('train_loaders', {}).items():
            train_loaders[c].generator.set_state(state)
        if best_state is not None:
            # Canonical best must match the selected complete resume state.
            # A newer complete best can supersede an older periodic last.
            save_best()
        if personal_best_state is not None:
            save_personal_best()
        elif save_personal and os.path.exists(checkpoint_prefix + '_bestP.pth'):
            os.remove(checkpoint_prefix + '_bestP.pth')
        print(f'[resume] continuing after round {start_round} (best X={selection["best_x_val"]}, '
              f'bad evaluations={selection["bad_evaluations"]})', flush=True)
    del resume_candidates
    for suffix in ('_rounds.jsonl', '_evals.jsonl'):
        trim_jsonl(prefix + suffix, start_round)

    def last_payload(round_num):
        payload = {'protocol_version': PROTOCOL_VERSION, 'experiment_fingerprint': fingerprint,
                'data_split': split_metadata(args),
                'model': model_metadata(args),
                'training_protocol': training_metadata(args),
                'round': round_num, 'method': method.state_dict(), 'efficiency': tracker.state_dict(),
                'selection': selection, 'best_state': best_state, 'best_runtime': best_runtime,
                'rng': capture_rng(),
                **({'personal_best_state': personal_best_state} if save_personal else {})}
        if (getattr(args, 'fedspu_lr_search', False) or getattr(args, 'compact_checkpoints', False)) and selection['best'] is not None:
            payload.pop('best_state')
            payload['best_checkpoint_reference'] = {'round': selection['best']['round']}
        return payload

    if hasattr(method, 'prepare_training'):
        if not method.selection_complete:
            if start_round:
                raise RuntimeError('Trained checkpoint is missing initial parameter selection')
            print('[GPS selection] one source-training gradient pass, no parameter updates', flush=True)
            statistics = method.prepare_training(train_loaders, tracker=tracker)
            tracker.record_selection(method.selection_payloads(), statistics)
            with open(prefix + '_selection.json', 'w') as stream:
                json.dump({'model': model_metadata(args), 'data_split': split_metadata(args),
                           'training_protocol': training_metadata(args), 'statistics': statistics,
                           'efficiency': tracker.snapshot()}, stream, indent=2)
            # Round zero persists the completed mask and selection cost. Resume
            # after a first-round failure must not select or charge for it again.
            save_checkpoint(checkpoint_prefix + '_last.pth', last_payload(0))
            print(f'[GPS selection] complete; mask={statistics["mask_sha256"]}; '
                  f'Params={tracker.snapshot()["params"]}', flush=True)
        elif not tracker.selection_recorded:
            raise RuntimeError('GPS checkpoint is missing its selection cost accounting')

    if selection['stopped_round'] is None:
        for round_idx in range(start_round, args.iters):
            round_num = round_idx + 1
            started = time.time()
            losses = {}
            feedback_seconds = 0.0
            needs_feedback = getattr(method, 'needs_aggregation_feedback', False)
            for c in visible:
                # 按 (seed, 轮次, 客户端) 固定打乱顺序，续训后与不中断时一致
                train_loaders[c].generator.manual_seed(args.seed * 1_000_003 + round_num * 101 + c)
                with tracker.track_client(c, device):
                    losses[c] = method.client_train(c, train_loaders[c], round_idx)
                if needs_feedback:
                    # GA needs this client's updated local model BEFORE it is
                    # replaced by another client or by the global broadcast.
                    feedback_started = time.perf_counter()
                    local_score = evaluate(method.model, val_loaders[c], device, class_names)['dice']
                    method.observe_client_validation(c, local_score)
                    feedback_seconds += time.perf_counter() - feedback_started
            method.server_aggre()
            ga_stats = None
            if needs_feedback:
                feedback_started = time.perf_counter()
                after_scores = {c: evaluate(method.model, val_loaders[c], device, class_names)['dice']
                                for c in visible}
                ga_stats = method.adjust_aggregation_weights(round_idx, after_scores)
                feedback_seconds += time.perf_counter() - feedback_started
                ga_stats = {**ga_stats, 'seconds': feedback_seconds}
                print(f'[GA round {round_num}] weights used={ga_stats["weights_used"]}; '
                      f'next={ga_stats["weights_next"]}; '
                      f'gaps={ga_stats["gaps_after_minus_before"]}', flush=True)
            tracker.complete_round(method.communication_payloads())
            elapsed = time.time() - started
            record = {'round': round_num, 'loss': losses, 'seconds': elapsed}
            if is_unified(args):
                record['learning_rates'] = method.learning_rate_state()
            if ga_stats is not None:
                record['aggregation_feedback'] = ga_stats
            if hasattr(method, 'last_aggregation'):
                record['aggregation'] = method.last_aggregation
            if hasattr(method, 'last_components'):
                # 带正则的方法另记各客户端各项损失的步均值（PEGO：分割损失、Preserve、Diversify、λ×正则）
                record['components'] = method.last_components
            append_jsonl(prefix + '_rounds.jsonl', record)
            print(f'Round {round_num}: loss ' + ', '.join(f'{clients[c]} {v:.4f}' for c, v in losses.items())
                  + f'; {elapsed / 60:.1f} min', flush=True)

            stop = False
            improved = False
            if is_due(round_num, args.iters, args.eval_every):
                if hasattr(method, 'evaluation_payloads'):
                    # 评估所需的额外上传/全局参数下载，训练广播已覆盖的参数不重复计费。
                    tracker.record_evaluation(method.evaluation_payloads())
                metrics = apply_selection(
                    evaluate_round(method, val_loaders, test_loaders, unseen_loader, device), args)
                (selection['best_x_val'], selection['early_stop_ref'],
                 selection['bad_evaluations'], improved) = update_selection(
                    metrics['X_val'], selection['best_x_val'], selection['early_stop_ref'],
                    selection['bad_evaluations'], args.min_delta)
                append_jsonl(prefix + '_evals.jsonl', {'round': round_num,
                                                     'dataset': spec['name'], 'client_names': clients,
                                                     'class_names': class_names, 'model': model_metadata(args),
                                                     'training_protocol': training_metadata(args),
                                                     'label_protocol': spec['labels']['protocol'],
                                                     'split_protocol': getattr(args, 'dataset_split_protocol', spec['split_protocol']),
                                                     'split_fingerprint': getattr(args, 'dataset_split_fingerprint', None),
                                                      'improved': improved,
                                                      'efficiency': tracker.snapshot(), **metrics})
                print(f'[Eval round {round_num}] ' + ', '.join(
                    f'{k}={metrics[k]:.4f}' for k in ('G_val', 'P_val', 'X_val', 'A_G', 'A_P', 'A_U', 'O_bar'))
                    + f'{" *best" if improved else ""}; bad evaluations {selection["bad_evaluations"]}',
                    flush=True)
                if improved:
                    selection['best'] = {'round': round_num, 'metrics': metrics, 'efficiency': tracker.snapshot()}
                    best_state = copy.deepcopy(method.state_dict())
                if save_personal and (selection['personal_best'] is None
                                      or metrics['P_val'] > selection['personal_best']['metrics']['P_val']):
                    selection['personal_best'] = {
                        'round': round_num, 'metrics': copy.deepcopy(metrics), 'efficiency': tracker.snapshot()}
                    personal_best_state = copy.deepcopy(method.state_dict())
                    save_personal_best()
                stop = (args.patience > 0 and selection['bad_evaluations'] >= args.patience
                        and round_num >= args.min_train_rounds)
            if stop or round_num == args.iters:
                selection['stopped_round'] = round_num
                selection['stopped_early'] = stop
            if improved:
                best_runtime = {'selection': copy.deepcopy(selection), 'efficiency': copy.deepcopy(tracker.state_dict()),
                                'rng': capture_rng()}
                if save_personal:
                    best_runtime['personal_best_state'] = personal_best_state
                save_best()
            if stop or is_due(round_num, args.iters, args.checkpoint_every):
                save_checkpoint(checkpoint_prefix + '_last.pth', last_payload(round_num))
            if stop:
                print(f'Early stopping at round {round_num}', flush=True)
                break

    if selection['best'] is None:
        raise RuntimeError('training finished without any validation evaluation')
    write_result(args, prefix, unseen, selection, tracker)
    return selection['best']['metrics']


def main():
    args = parse_args()
    folds = range(len(spec_for(args)['clients'])) if args.unseen_client_id == 'all' else [int(args.unseen_client_id)]
    for unseen in folds:
        run_single_experiment(args, unseen)


if __name__ == '__main__':
    main()
