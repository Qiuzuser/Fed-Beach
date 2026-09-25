"""Persistent configuration, sample manifests and learning curves for CLIP runs."""

import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

import torch

from util.evalandprint import _experiment_metadata, _experiment_fingerprint


def _path(checkpoint, suffix):
    return Path(checkpoint).with_suffix('').with_name(
        Path(checkpoint).stem + suffix)


def _json_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(_json_value(value), stream, indent=2, ensure_ascii=False,
                  allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_run_config(args, algorithm, loaders, checkpoint, tracker):
    """Capture actual optimizer groups, data membership and source at startup."""
    packages = {}
    for name in ('torch', 'torchvision', 'open_clip_torch', 'transformers',
                 'numpy', 'pandas', 'pyarrow', 'Pillow', 'timm', 'scikit-learn'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    dataset_counts, transforms = {}, {}
    with _path(checkpoint, '_split_manifest.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['client', 'split', 'image_path', 'label'])
        datasets = [(cid, split, loader)
                    for split, group in zip(('train', 'validation', 'test'), loaders)
                    for cid, loader in enumerate(group) if loader is not None]
        if getattr(args, 'unseen_data', None) is not None:
            datasets.append((args.unseen_client, 'unseen', args.unseen_data))
        for cid, split, loader in datasets:
            dataset_counts.setdefault(cid, {})[split] = len(loader.dataset)
            transforms.setdefault(split, repr(getattr(loader.dataset, 'transform', None)))
            frame = getattr(loader.dataset, 'df', None)
            if frame is not None and 'image' in frame and 'label' in frame:
                for image, label in zip(frame['image'], frame['label']):
                    writer.writerow([cid, split, image.get('path', ''), int(label)])
            elif hasattr(loader.dataset, 'img_paths') and hasattr(loader.dataset, 'labels'):
                for image_path, label in zip(loader.dataset.img_paths, loader.dataset.labels):
                    writer.writerow([cid, split, image_path, int(label)])

    optimizer_configs = []
    for optimizer in getattr(algorithm, 'optimizers', []):
        if optimizer is None:
            optimizer_configs.append(None)
            continue
        optimizer_configs.append({
            'class': type(optimizer).__module__ + '.' + type(optimizer).__name__,
            'groups': [{**{k: _json_value(v) for k, v in group.items() if k != 'params'},
                        'parameter_count': sum(p.numel() for p in group['params']),
                        'initial_active_parameter_count': sum(p.numel() for p in group['params']
                                                              if p.requires_grad)}
                       for group in optimizer.param_groups],
        })
    root = Path(__file__).resolve().parents[1]
    sources = [root / name for name in (
        'main_leave_one_out.py', 'BENCHMARK_PROTOCOL.md',
        'run_isic_benchmark.sh', 'run_gdr_benchmark.sh',
        'run_camelyon17_benchmark.sh', 'run_covidxr_benchmark.sh')]
    for directory in ('alg', 'datautil', 'network', 'util', 'tools'):
        sources.extend(sorted((root / directory).rglob('*.py')))
    if args.alg == 'clipast':
        sources.extend([root / 'docs/CLIP_FedAvg_AST.md', root / 'docs/licenses/CLIP-AST.txt'])
    source_hashes = {}
    with zipfile.ZipFile(_path(checkpoint, '_source.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            relative = str(source.relative_to(root))
            source_hashes[relative] = _sha256(source)
            archive.write(source, relative)
    dataset_files = {}
    for name in getattr(args, 'gdr_source_split_files', []):
        source = Path(name)
        dataset_files[str(source)] = {'bytes': source.stat().st_size, 'sha256': _sha256(source)}
    if getattr(args, 'dataset_split_manifest', None):
        split_manifest = Path(args.dataset_split_manifest)
        for source in (split_manifest, split_manifest.parent / 'assignments.csv'):
            dataset_files[str(source)] = {'bytes': source.stat().st_size, 'sha256': _sha256(source)}
    if args.dataset == 'fed_isic2019':
        for source in sorted((Path(args.root_dir) / 'fed-isic2019' / 'data').glob('*.parquet')):
            dataset_files[str(source)] = {'bytes': source.stat().st_size,
                                          'sha256': _sha256(source)}
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, text=True,
                         capture_output=True, check=False)
    gpu = (torch.cuda.get_device_properties(args.device)
           if torch.device(args.device).type == 'cuda' and torch.cuda.is_available() else None)
    loss = algorithm.loss_fun
    config = {
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': [sys.executable, *sys.argv],
        'arguments': {key: _json_value(value) for key, value in vars(args).items()
                      if key not in ('unseen_data', 'random_state')},
        'experiment_metadata': _experiment_metadata(args),
        'experiment_fingerprint': _experiment_fingerprint(args),
        'optimizer_configs_by_client': optimizer_configs,
        'loss': {'class': type(loss).__name__, 'reduction': loss.reduction,
                 'label_smoothing': getattr(loss, 'label_smoothing', None),
                 'ignore_index': getattr(loss, 'ignore_index', None),
                 'weight': None if getattr(loss, 'weight', None) is None else loss.weight.tolist()},
        'objective': ('cross_entropy + ast_image_weight * image_L1 + ast_text_weight * text_L1 '
                      '+ ast_logit_weight * KL(teacher || student)/(B*C); '
                      'normalized features, logit scale 100, same loss in both stages'
                      if args.alg == 'clipast' else
                      'cross_entropy + pego_lambda * sum(Preserve + Diversify), '
                      'official code transpose convention, both towers Q/K/V; FP32 penalties'
                      if args.alg == 'fedpego' else
                      'cross_entropy + trip_anchor * teacher_to_student_soft_cross_entropy; T=1'
                      if args.alg == 'tripclip' else
                      'training: (CE(image_to_text, arange(B)) + CE(text_to_image, arange(B))) / 2; '
                      'B-by-B with duplicate class texts, skip B<2; evaluation: class cross_entropy'
                      if args.alg == 'fedclip' else
                      'batch symmetric contrastive CE + private MLP CE + 0.04 * symmetric class-wise KL(T=2)'
                      if args.alg == 'fedmedclip' else
                      'class cross_entropy; private full data pass then shared full data pass per LocalAlt cycle'
                      if args.alg == 'fedselect' else type(loss).__name__),
        'scheduler': ([None if scheduler is None else {
            'class': type(scheduler).__module__ + '.' + type(scheduler).__name__,
            'state': scheduler.state_dict(),
            'step_unit': getattr(algorithm, 'scheduler_step_unit', 'local optimizer update'),
        } for scheduler in algorithm.schedulers]
            if hasattr(algorithm, 'schedulers') else None),
        'loss_aggregation': ('training sample-weighted mean; evaluation averages clients equally'
                             if args.alg == 'tripclip' else
                             'training mean over non-singleton batches (zero if all skipped); '
                             'evaluation averages clients equally'
                             if args.alg in ('fedclip', 'fedmedclip') else
                             'mean of batch mean losses; evaluation averages clients equally'),
        'gradient_accumulation_steps': 1,
        'cpu_torch_threads': torch.get_num_threads(),
        'gradient_clipping': 3.5 if args.alg == 'fedselect' and getattr(args, 'fedselect_clip_grad', False) else None,
        'actual_training_data_passes_per_round': (2 * args.la_epochs if args.alg == 'fedselect' else args.wk_iters),
        'selection_stage': ({
            'extra_epochs_per_visible_client': args.ast_search_epochs,
            'candidates': algorithm.server_model.ast_blocks,
            'reset_to_pretrained_after_selection': True,
            'cost_records': 'first entry of _algorithm_rounds.jsonl; search is additional to reported FL rounds',
            'search_scheduler': 'CosineAnnealingLR over search_epochs * local_batches',
        } if args.alg == 'clipast' else None),
        'checkpoint_policy': {
            'latest_every_rounds': getattr(args, 'checkpoint_every', 10),
            'save_latest_on_final_round': True,
            'save_latest_on_early_stop': True,
            'evaluation_every_rounds': args.eval_every,
            'best': 'strict maximum validation X=(G_val+P_val)/2 at evaluation',
            'training_loss_every_round': True,
        },
        'precision': {'autocast': 'bfloat16', 'quantized': False,
                      'parameter_dtypes': sorted({str(p.dtype) for p in algorithm.server_model.parameters()})},
        'aggregation_weights': algorithm.client_weight,
        'dataset_counts': dataset_counts,
        'dataset_files': dataset_files,
        'transforms': transforms,
        'class_prompt_template': ('a picture of a {name}' if args.alg == 'fedmedclip' else
                                  '[image-routed prompt mixture] {name}.' if args.alg == 'tripclip' else
                                  '[learned context] {name}.' if args.alg == 'promptfl'
                                  else 'a photo of a {name}.'),
        'parameters': {name: {'shape': list(p.shape), 'numel': p.numel(),
                               'requires_grad': p.requires_grad, 'dtype': str(p.dtype)}
                       for name, p in algorithm.server_model.named_parameters()},
        'initial_efficiency': tracker.snapshot(),
        'private_classifier_parameters': [None if module is None else {
            name: {'shape': list(p.shape), 'numel': p.numel(), 'requires_grad': p.requires_grad}
            for name, p in module.named_parameters()}
            for module in getattr(algorithm, 'client_mlps', [])],
        'metric': ('BACC: mean recall across every local class; manifest verifies complete class coverage'
                   if args.dataset == 'fed_covidxr' else
                   'BACC: mean recall over labels present in the evaluated dataset'),
        'selection': 'strict maximum validation X=(G_val+P_val)/2; tests never select a checkpoint',
        'test_evaluation': 'every evaluation round, after aggregation and broadcast',
        'environment': {'python': sys.version, 'platform': platform.platform(),
                        'packages': packages, 'cuda': torch.version.cuda,
                        'cudnn': torch.backends.cudnn.version(),
                        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                        'gpu': None if gpu is None else {'name': gpu.name, 'total_memory': gpu.total_memory},
                        'threads': torch.get_num_threads(),
                        'cudnn_deterministic': torch.backends.cudnn.deterministic,
                        'cudnn_benchmark': torch.backends.cudnn.benchmark},
        'git_commit': git.stdout.strip(),
        'source_sha256': source_hashes,
    }
    _write_json(_path(checkpoint, '_config.json'), config)


def record_training(checkpoint, round_num, client, epoch, loss, seconds, num_samples,
                    components=None):
    path = _path(checkpoint, '_training.csv')
    exists = path.exists()
    with path.open('a', newline='') as stream:
        writer = csv.writer(stream)
        if not exists:
            writer.writerow(['round', 'client', 'local_epoch', 'local_train_loss',
                             'seconds', 'num_samples'])
        writer.writerow([round_num, client, epoch, float(loss), seconds, num_samples])
    if components is not None:
        path = _path(checkpoint, '_training_components.csv')
        exists = path.exists()
        with path.open('a', newline='') as stream:
            writer = csv.writer(stream)
            if not exists:
                writer.writerow(['round', 'client', 'local_epoch', *components])
            writer.writerow([round_num, client, epoch, *[float(v) for v in components.values()]])


def record_evaluation(checkpoint, record):
    with _path(checkpoint, '_evaluations.jsonl').open('a') as stream:
        stream.write(json.dumps(_json_value(record), allow_nan=False) + '\n')
    refresh_curves(checkpoint)


def record_algorithm_round(checkpoint, record):
    """Persist dynamic selections and probe costs independently of evaluation."""
    with _path(checkpoint, '_algorithm_rounds.jsonl').open('a') as stream:
        stream.write(json.dumps(_json_value(record), allow_nan=False) + '\n')


def refresh_curves(checkpoint):
    from tools.plot_curves import plot_single
    import matplotlib.pyplot as plt

    metrics = _path(checkpoint, '_metrics.csv')
    if metrics.exists():
        plot_single(str(metrics))
    training = _path(checkpoint, '_training.csv')
    if not training.exists():
        return
    series = {}
    with training.open() as stream:
        for row in csv.DictReader(stream):
            series.setdefault(row['client'], []).append(
                (int(row['round']), float(row['local_train_loss'])))
    fig, ax = plt.subplots(figsize=(8, 5))
    for client, values in sorted(series.items()):
        ax.plot([x for x, _ in values], [y for _, y in values], label=f'Client {client}')
    ax.set(xlabel='Communication round', ylabel='Local training objective',
           title='Local training loss before aggregation')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(_path(checkpoint, '_training_loss.png'), dpi=140)
    plt.close(fig)
    components = _path(checkpoint, '_training_components.csv')
    if components.exists():
        by_round = {}
        with components.open() as stream:
            for row in csv.DictReader(stream):
                by_round.setdefault(int(row['round']), []).append(row)
        if not by_round:
            return
        fields = set(next(iter(by_round.values()))[0])
        is_fedmedclip = 'class_kl_loss' in fields
        keys = (('contrastive_loss', 'mlp_loss', 'class_kl_loss', 'total_loss')
                if is_fedmedclip else ('private_loss', 'shared_loss', 'total_loss')
                if 'private_loss' in fields else
                ('classification_loss', 'preserve_loss', 'diversify_loss',
                 'weighted_regularization', 'total_loss'))
        secondary_keys = {'preserve_loss', 'diversify_loss', 'class_kl_loss'} & fields
        fig, axes = plt.subplots(1, 2 if secondary_keys else 1,
                                 figsize=(12, 4) if secondary_keys else (8, 4),
                                 squeeze=False)
        axes = axes.ravel()
        rounds = sorted(by_round)
        for key in keys:
            if key not in fields:
                continue
            values = [sum(float(row[key]) for row in by_round[r]) / len(by_round[r])
                      for r in rounds]
            axis = axes[1] if key in ('preserve_loss', 'diversify_loss', 'class_kl_loss') else axes[0]
            axis.plot(rounds, values, label=key)
        for axis in axes:
            axis.set(xlabel='Communication round', ylabel='Client mean of batch-mean loss')
            axis.grid(alpha=.3)
            axis.legend()
        axes[0].set_title('FedMedCLIP training losses' if is_fedmedclip else 'Training objective')
        if secondary_keys:
            axes[1].set_title('Class KL (coefficient 0.04 in total)' if is_fedmedclip
                              else 'Unweighted PEGO penalties')
        fig.tight_layout()
        fig.savefig(_path(checkpoint, '_training_components.png'), dpi=140)
        plt.close(fig)


def record_final(checkpoint, results):
    _write_json(_path(checkpoint, '_result.json'), results)
    refresh_curves(checkpoint)
