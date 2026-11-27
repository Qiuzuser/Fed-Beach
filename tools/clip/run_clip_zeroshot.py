#!/usr/bin/env python3
"""Evaluate the pinned pretrained CLIP backbone without any training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datautil.clip.clip_unified import load_frame, make_loaders
from main_clip import fp32
from network.CLIP.unified import UnifiedCLIP, asset_identity, load_native
from util.clip.metrics import evaluate, macro
from util.clip.protocol import (BACKBONES, EVALUATION_METRICS, DEFAULT_ASSETS, ROOT, json_write, sha256_file,
                                AUC_PROTOCOL, metric_model_dir, DATASETS, dataset_spec, source_identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone', choices=BACKBONES, required=True)
    parser.add_argument('--dataset', choices=DATASETS, default='isic')
    parser.add_argument('--eval_metric', choices=EVALUATION_METRICS, default='acc')
    parser.add_argument('--data_root', type=Path)
    parser.add_argument('--split_dir', type=Path)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    parser.add_argument('--output_root', type=Path)
    parser.add_argument('--output_dir', type=Path, help='Exact method directory; fold subdirectories are created inside it')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--eval_batch', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--fold', choices=('all','0','1','2','3','4','5'), default='all')
    args = parser.parse_args()
    spec = dataset_spec(args.dataset)
    if args.data_root is None: args.data_root = spec['data_root']
    if args.output_root is None:
        args.output_root = (ROOT / ('result' if args.dataset == 'gdr' else f'result/CLIP_ISIC_{args.eval_metric.upper()}')
                            if args.eval_metric in ('acc', 'auc') else
                            ROOT / ('result/CLIP_GDR_70_10_20_v2' if args.dataset == 'gdr' else 'result'))
    model_dir = metric_model_dir(args.backbone, args.eval_metric)
    if args.output_dir is None: args.output_dir = args.output_root / model_dir / 'zeroshot'
    if args.eval_batch < 1 or args.num_workers < 0:
        parser.error('eval_batch must be positive and num_workers non-negative')
    args.batch, args.smoke_samples = 32, 0
    fp32(args.seed)
    model_identity = asset_identity(args.assets, args.backbone)
    frame, data_identity = load_frame(args.data_root, args.split_dir, dataset=args.dataset)
    native, tokenizer = load_native(args.assets, args.backbone)
    model = UnifiedCLIP(native, tokenizer, args.backbone, 'fedavg', dataset=args.dataset).to(args.device)
    model.requires_grad_(False)
    model.eval()
    pretrained = {'model': model_identity, 'data': data_identity,
                  'evaluation_metric': args.eval_metric,
                  'auc': dict(AUC_PROTOCOL),
                  'asset_directory': str((args.assets/args.backbone).resolve()),
                  'implementation': source_identity(),
                  'source_sha256': sha256_file(__file__), 'seed': args.seed,
                  'eval_batch': args.eval_batch, 'training_rounds': 0,
                  'classifier_head': False,
                  'prediction': 'native_pretrained_image_class_text_logits',
                  'baseline_exception': 'no_trained_Linear_head; no_random_classifier_fusion',
                  'classes': list(spec['classes']), 'clients': list(spec['clients']),
                  'text_template': spec['template'], 'dataset': args.dataset}
    # One model and one deterministic evaluation per client are shared by all folds.
    scores = {}
    for fold in (range(6) if args.fold=='all' else [int(args.fold)]):
        args.unseen = fold
        _, _, visible, unseen = make_loaders(frame, args)
        if 'all' not in scores.get(fold, {}):
            scores.setdefault(fold, {})['all'] = evaluate(model, unseen, args.device)
        for client, loader in visible.items():
            if 'test' not in scores.get(client, {}):
                scores.setdefault(client, {})['test'] = evaluate(model, loader, args.device)
        global_scores = {client: scores[client]['test'] for client in visible}
        unseen_score = scores[fold]['all']
        g = macro(global_scores, args.eval_metric)
        u = macro({'unseen': unseen_score}, args.eval_metric)
        result = {'version':spec['version'], 'dataset':args.dataset,
                  'evaluation_metric':args.eval_metric,
                  'test_evaluated':True, 'smoke_samples':0,
                  'backbone': args.backbone, 'alg': 'zeroshot', 'unseen': fold,
                  'seed': args.seed, 'training_rounds': 0, 'best_round': 0,
                  'G': g, 'P': g, 'U': u,
                  'O': (2 * g + u) / 3,
                  'details': {'G_test': global_scores, 'P_test': global_scores, 'U': unseen_score},
                  'pretrained': pretrained,
                  'checkpoint': None}
        output = args.output_dir / f'unseen{fold}_seed{args.seed}'
        output.mkdir(parents=True, exist_ok=True)
        json_write(output / 'pretrained.json', pretrained)
        json_write(output / 'result.json', result)
        print(json.dumps({'fold': fold, 'evaluation_metric': args.eval_metric, 'G': g, 'U': u, 'O': result['O']}), flush=True)


if __name__ == '__main__':
    main()
