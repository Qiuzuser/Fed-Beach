#!/usr/bin/env python3
"""Frozen, zero-external-prompt SAM/MedSAM baseline; no fitting or selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from datautil.common.split_common import sha256_file, write_json
from datautil.sam.nuclei_sam import NucleiSegDataset
from datautil.sam.nuclei_split import (CLIENTS, DEFAULT_ROOT, DEFAULT_SPLIT_DIR,
                                     LABEL_PROTOCOL, load_split)
from datautil.sam.sam_tasks import DEFAULT_CHECKPOINTS, implementation_sha256
from network.SAM.sam_seg import SAMInputNormalization
from network.SAM.segment_anything import sam_model_registry
from util.sam.metrics import dice_scores

METHOD = 'zero_train_sam'
PROTOCOL = 'sam_zero_train_native_single_mask_v1'


class ZeroTrainSAM(nn.Module):
    """Use SAM's pretrained single-mask token, with no learned task head."""

    def __init__(self, checkpoint, backbone):
        super().__init__()
        self.sam = sam_model_registry['vit_b'](checkpoint=checkpoint)
        self.normalizer = SAMInputNormalization(backbone)
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        images = self.normalizer(images)
        sparse, dense = self.sam.prompt_encoder(points=None, boxes=None, masks=None)
        masks, _ = self.sam.mask_decoder(
            image_embeddings=self.sam.image_encoder(images),
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse.expand(len(images), -1, -1),
            dense_prompt_embeddings=dense.expand(len(images), -1, -1, -1),
            multimask_output=False)
        return masks


def fold_results(records, identity, memory_bytes, elapsed):
    """Derive all seven folds from one prediction per image; no score selection."""
    def metric(rows):
        if not rows:
            raise ValueError('Empty baseline evaluation partition')
        dice = sum(r['dice'] for r in rows) / len(rows)
        return {'dice': dice, 'nucleus_dice': dice, 'n': len(rows)}

    results = []
    for unseen in range(7):
        visible = [c for c in range(7) if c != unseen]
        val = {c: metric([r for r in records if r['client_id'] == c and r['split'] == 'validation'])
               for c in visible}
        test = {c: metric([r for r in records if r['client_id'] == c and r['split'] == 'test'])
                for c in visible}
        target = metric([r for r in records if r['client_id'] == unseen])
        g = sum(test[c]['dice'] for c in visible) / len(visible)
        gval = sum(val[c]['dice'] for c in visible) / len(visible)
        efficiency = {'completed_rounds': 0, 'trainable_params': 0, 'params': '0.000M(0.00%)',
                      'reference_params': 93_735_472, 'comm_bytes': 0, 'upload_bytes': 0,
                      'download_bytes': 0, 'peak_cuda_bytes': memory_bytes,
                      'memory_phase': 'evaluation_only', 'unique_evaluation_images': len(records),
                      'all_folds_shared_evaluation_seconds': elapsed}
        results.append({'alg': METHOD, 'dataset': 'Nuclei', 'seed': identity['seed'],
                        'model': identity['model'], 'client_names': CLIENTS,
                        'class_names': ['Nucleus'], 'unseen_client': unseen,
                        'unseen_name': CLIENTS[unseen], 'visible_clients': visible,
                        'best_round': 0, 'stopped_round': 0, 'stopped_early': False,
                        'selection_metric': 'none_fixed_pretrained_model', 'selection_score': None,
                        'training_steps': 0, 'training_images': 0,
                        'G_val': gval, 'P_val': gval, 'X_val': gval,
                        'validation_usage': 'diagnostic_only_no_model_or_mask_selection',
                        'A_G': g, 'A_P': g, 'A_U': target['dice'],
                        'O_bar': (2*g + target['dice'])/3,
                        'details_at_best': {'G_val': val, 'P_val': val, 'G_test': test,
                                            'P_test': test, 'U': target},
                        'efficiency_at_best': efficiency, 'efficiency_at_stop': efficiency,
                        'baseline_protocol': PROTOCOL, 'identity': identity,
                        'precision': 'fp32 (no AMP, TF32 disabled)'})
    return results


def run(args):
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed)
    frame, manifest, manifest_path = load_split(args.data_root, args.split_dir)
    identity = {'protocol': PROTOCOL, 'seed': args.seed, 'labels': LABEL_PROTOCOL,
                'split_sha256': manifest['assignments_sha256'],
                'split_manifest_sha256': sha256_file(manifest_path),
                'script_sha256': sha256_file(Path(__file__)),
                'model': {'backbone': args.backbone, 'architecture': 'vit_b',
                          'checkpoint_sha256': sha256_file(args.sam_checkpoint),
                          'input_normalization': args.backbone, 'external_prompts': 'none',
                          'implementation_sha256': implementation_sha256(),
                          'output': 'pretrained mask token 0; multimask_output=False; no task head'}}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.validate_only:
        return {'identity': identity, 'identity_sha256': identity_hash,
                'images': len(frame), 'folds': 7}
    output = Path(args.save_path)
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output/'_baseline_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Baseline output belongs to different weights/data/code')
    write_json(identity_path, identity)
    completion = output/'zero_train_summary.json'
    if completion.exists():
        existing = json.loads(completion.read_text())
        if existing['identity_sha256'] != identity_hash:
            raise ValueError('Baseline summary belongs to different weights/data/code')
        if all((output/name).is_file() and sha256_file(output/name) == digest
               for name,digest in existing['output_sha256'].items()):
            return existing
        raise ValueError('Baseline completion files are missing or modified')
    model = ZeroTrainSAM(args.sam_checkpoint, args.backbone).to(device=device, dtype=torch.float32)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    records = []
    started = time.perf_counter()
    predictions = output/'per_image_dice.jsonl'
    temporary = predictions.with_suffix('.jsonl.tmp')
    with temporary.open('w') as stream, torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for cid,client in enumerate(CLIENTS):
            local = frame[frame.client == client].sort_values('filename')
            filenames = list(local.filename)
            split_by_name = dict(zip(local.filename, local.split))
            dataset = NucleiSegDataset(args.data_root, client, filenames)
            loader = DataLoader(dataset, batch_size=args.eval_batch, shuffle=False,
                                num_workers=args.num_workers, pin_memory=device.type=='cuda')
            offset = 0
            for images,labels in loader:
                logits = model(images.to(device))
                scores = dice_scores(logits,labels.to(device)).flatten().cpu().tolist()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError('Non-finite zero-training baseline output')
                for name,score in zip(filenames[offset:offset+len(images)],scores):
                    row = {'sample_id':f'{client}/{name}','client_id':cid,'client':client,
                           'filename':name,'split':split_by_name[name],'dice':score}
                    records.append(row)
                    stream.write(json.dumps(row)+'\n')
                offset += len(images)
            print(f'{args.backbone} {client}: {offset} images evaluated',flush=True)
    if len(records) != len(frame):
        raise ValueError('Not every fixed-manifest image was evaluated')
    temporary.replace(predictions)
    elapsed = time.perf_counter()-started
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
    results = fold_results(records,identity,peak,elapsed)
    paths = [predictions]
    for result in results:
        path = output/f'{METHOD}_unseen{result["unseen_client"]}_seed{args.seed}_result.json'
        write_json(path,result)
        paths.append(path)
    summary = {'method':METHOD,'backbone':args.backbone,'identity_sha256':identity_hash,
               'folds':7,'unique_images':len(records),'training_rounds':0,'training_steps':0,
               'trainable_params':0,'comm_bytes':0,'peak_cuda_bytes':peak,'seconds':elapsed,
               'metrics':{key:sum(r[key] for r in results)/7 for key in ('A_G','A_P','A_U','O_bar')},
               'output_sha256':{p.name:sha256_file(p) for p in paths}}
    write_json(completion,summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone',choices=('sam','medsam'),required=True)
    parser.add_argument('--sam_checkpoint')
    parser.add_argument('--data_root',default=DEFAULT_ROOT)
    parser.add_argument('--split_dir',default=str(DEFAULT_SPLIT_DIR))
    parser.add_argument('--save_path',required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--eval_batch',type=int,default=1)
    parser.add_argument('--num_workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--validate_only',action='store_true')
    args = parser.parse_args()
    args.sam_checkpoint = args.sam_checkpoint or DEFAULT_CHECKPOINTS[args.backbone]
    if args.eval_batch < 1 or args.num_workers < 0:
        parser.error('Invalid evaluation batch or workers')
    print(json.dumps(run(args),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
