"""Immutable ISIC/GDR membership and independently seeded common augmentation."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from datautil.clip.isic_split import load_split
from util.clip.protocol import CLIENTS, CLASS_CODES, MEAN, STD, seed_for, sha256_file, dataset_spec


class ISICTransform:
    def __init__(self, training):
        self.training = training

    def __call__(self, image, seed=0):
        image = F.resize(image.convert('RGB'), [224,224], InterpolationMode.BICUBIC, antialias=True)
        if self.training:
            generator = torch.Generator().manual_seed(seed)
            if torch.rand((), generator=generator).item() < .5:
                image = F.hflip(image)
            if torch.rand((), generator=generator).item() < .5:
                image = F.vflip(image)
            angle = torch.rand((), generator=generator).item()*30-15
            image = F.rotate(image, angle, InterpolationMode.BILINEAR, expand=False, fill=(123,117,104))
            factors = .9 + .2*torch.rand(2, generator=generator)
            for which in torch.randperm(2, generator=generator).tolist():
                image = (F.adjust_brightness(image, float(factors[0])) if which == 0 else
                         F.adjust_contrast(image, float(factors[1])))
        return F.normalize(F.to_tensor(image), MEAN, STD)


class ISICDataset(Dataset):
    def __init__(self, frame, client, training, seed=0):
        self.df = frame.sort_values('image_id').reset_index(drop=True)
        self.client, self.seed = int(client), seed
        self.transform = ISICTransform(training)
        self.round, self.epoch = 0, 0

    def __len__(self):
        return len(self.df)

    def set_epoch(self, round_num, epoch=0):
        self.round, self.epoch = round_num, epoch

    def __getitem__(self, index):
        row = self.df.iloc[index]
        value = row.image
        encoded = value.get('bytes') if isinstance(value, dict) else value if isinstance(value, bytes) else None
        with Image.open(io.BytesIO(encoded) if encoded is not None else value['path']) as source:
            image = source.convert('RGB')
        augment_seed = seed_for(self.seed, 'augmentation', self.round, self.epoch, self.client, row.image_id)
        return self.transform(image, augment_seed), int(row.label)


def load_frame(data_root, split_dir=None, dataset='isic'):
    if dataset == 'gdr':
        from datautil.clip.gdr_split import load_split as load_gdr_split, image_root
        assignments, manifest, path = load_gdr_split(data_root, split_dir)
        root = image_root(data_root)
        frame = assignments.copy()
        frame['image'] = frame.path.map(lambda name: {'path': str(root/name)})
        spec = dataset_spec(dataset)
        metadata = {'dataset': dataset, 'protocol': manifest['protocol'],
                    'split_seed': manifest['split_seed'], 'split_units': manifest['split_units'],
                    'retention_policy': manifest['retention_policy'],
                    'verification_sha256': manifest['verification_sha256'],
                    'assignments_sha256': manifest['assignments_sha256'],
                    'manifest': str(path), 'manifest_sha256': sha256_file(path),
                    'clients': list(spec['clients']), 'classes': list(spec['classes']),
                    'counts': manifest['clients']}
        return frame, metadata
    if dataset != 'isic':
        raise ValueError(f'Unknown CLIP dataset: {dataset}')
    root = Path(data_root)
    assignments, manifest, path = load_split(root, split_dir)
    if set(assignments.center) != set(range(6)):
        raise ValueError('Unified ISIC requires the six original source clients')
    frames = []
    for split in ('train','test'):
        raw = pd.read_parquet(root/'data'/f'{split}-00000-of-00001.parquet')
        raw['source_split'], raw['source_row'] = split, np.arange(len(raw))
        frames.append(raw)
    raw = pd.concat(frames, ignore_index=True).set_index(['source_split','source_row'], verify_integrity=True)
    selected = raw.loc[pd.MultiIndex.from_frame(assignments[['source_split','source_row']])].reset_index(drop=True)
    ids = selected.image.map(lambda image: Path(image['path']).stem)
    if not (ids.eq(assignments.image_id).all() and selected.label.eq(assignments.label).all()
            and selected.center.eq(assignments.center).all()):
        raise ValueError('Fixed ISIC manifest does not match source images, labels or clients')
    frame = assignments.copy()
    frame['image'] = selected.image
    metadata = {'protocol': manifest['protocol'], 'assignments_sha256': manifest['assignments_sha256'],
                'manifest': str(path), 'manifest_sha256': sha256_file(path),
                'clients': list(CLIENTS), 'classes': list(CLASS_CODES), 'counts': manifest['clients']}
    return frame, metadata


def make_loaders(frame, args):
    if args.unseen not in range(6):
        raise ValueError('CLIP held-out client must be 0..5')
    def loader(client, split):
        part = frame[frame.center == client]
        if split != 'all':
            part = part[part.split == split]
        if args.smoke_samples:
            part = part.sort_values('image_id').iloc[:args.smoke_samples]
        train = split == 'train'
        dataset = ISICDataset(part, client, train, args.seed)
        if not len(dataset):
            raise ValueError(f'Empty {split} set for client {client}')
        return DataLoader(dataset, batch_size=args.batch if train else args.eval_batch,
            shuffle=train, drop_last=False, num_workers=args.num_workers,
            generator=torch.Generator().manual_seed(seed_for(args.seed,'loader',client,split)),
            pin_memory=str(args.device).startswith('cuda'), persistent_workers=False)
    visible = [c for c in range(6) if c != args.unseen]
    return ({c:loader(c,'train') for c in visible}, {c:loader(c,'validation') for c in visible},
            {c:loader(c,'test') for c in visible}, loader(args.unseen,'all'))
