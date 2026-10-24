"""Dataset/backbone metadata for SAM entry points, without global mutation."""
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
    return {'backbone': getattr(args, 'backbone', 'sam'), 'architecture': 'vit_b',
            'checkpoint': str(args.sam_checkpoint),
            'checkpoint_sha256': getattr(args, 'checkpoint_sha256', None),
            'input_normalization': getattr(args, 'input_normalization', 'unit'),
            'external_prompts': 'none'}


def identify_checkpoint(args):
    """Fingerprint checkpoint bytes, not just a mutable filename."""
    path = Path(args.sam_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'{args.backbone} checkpoint not found: {path}')
    args.checkpoint_sha256 = sha256_file(path)
    return model_metadata(args)
