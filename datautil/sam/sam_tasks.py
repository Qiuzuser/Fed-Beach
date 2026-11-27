"""Dataset/backbone metadata for SAM entry points, without global mutation."""
from functools import lru_cache
import hashlib
from pathlib import Path

from datautil.sam import nuclei_split
from datautil.common.split_common import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINTS = {
    'sam': '/public/xingyuezhao/research/icml/sam_vit_b_01ec64.pth',
    'medsam': str(PROJECT_ROOT / 'checkpoints' / 'medsam_vit_b.pth'),
}


def task_spec(dataset):
    if dataset == 'nuclei':
        return dict(name='Nuclei', clients=nuclei_split.CLIENTS, classes=nuclei_split.CLASS_NAMES,
                    protocol='sam_nuclei_loo_v1', labels=nuclei_split.label_metadata(),
                    split_protocol=nuclei_split.SPLIT_PROTOCOL,
                    root=nuclei_split.DEFAULT_ROOT, results=nuclei_split.DEFAULT_RESULT_DIR)
    raise ValueError(f'Unknown SAM dataset: {dataset}')


def spec_for(args):
    return task_spec(getattr(args, 'dataset', 'nuclei'))


def model_metadata(args):
    metadata = {'backbone': getattr(args, 'backbone', 'sam'), 'architecture': 'vit_b',
                'checkpoint': str(args.sam_checkpoint),
                'checkpoint_sha256': getattr(args, 'checkpoint_sha256', None),
                'input_normalization': getattr(args, 'input_normalization', 'unit'),
                'external_prompts': 'none'}
    if getattr(args, 'recipe', 'legacy') == 'unified':
        metadata.update(output='pretrained mask token 0; no added task head',
                        output_mode='mask0', task_head=False)
        metadata['implementation_sha256'] = implementation_sha256()
    return metadata


@lru_cache(maxsize=1)
def implementation_sha256():
    """Pin the loaded run's SAM implementation as well as its weight bytes."""
    paths = {PROJECT_ROOT / name for name in (
        'main_sam.py', 'util/common/benchmark_protocol.py',
        'network/common/lora.py', 'network/common/trip_routing.py',
        'datautil/common/split_common.py')}
    for directory in ('network/SAM', 'alg/SAM', 'util/sam', 'datautil/sam'):
        paths.update((PROJECT_ROOT / directory).rglob('*.py'))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode('utf-8') + b'\0')
        digest.update(sha256_file(path).encode('ascii') + b'\n')
    return digest.hexdigest()


def identify_checkpoint(args):
    """Fingerprint checkpoint bytes, not just a mutable filename."""
    path = Path(args.sam_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'{args.backbone} checkpoint not found: {path}')
    args.checkpoint_sha256 = sha256_file(path)
    return model_metadata(args)
