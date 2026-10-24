"""Fed-ISIC2019 compatibility loaders; new experiments use clip_unified.py."""
import os
import io
import torch
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image


def get_data(data_name):
    if data_name != 'fed_isic2019':
        raise ValueError('Only Fed-ISIC2019 is supported for CLIP')
    return fed_isic2019


ISIC_LABEL_NAMES = [
    'Melanoma',
    'Melanocytic nevi',
    'Basal cell carcinoma',
    'Actinic keratosis',
    'Benign keratosis',
    'Dermatofibroma',
    'Vascular lesions',
    'Squamous cell carcinoma',
]

_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
_CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

ISIC_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

ISIC_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

# Each center is a separate client (6 clients total)
ISIC_CENTER_TO_CLIENT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


class FedISIC2019Dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_data = row['image']
        if isinstance(img_data, dict):
            img_bytes = img_data.get('bytes', None)
        elif isinstance(img_data, bytes):
            img_bytes = img_data
        else:
            img_bytes = None

        if img_bytes is not None:
            image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        else:
            image = Image.open(img_data['path']).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        label = int(row['label'])
        return image, label


def _load_isic_parquet(root_dir):
    train_path = os.path.join(root_dir, 'data/train-00000-of-00001.parquet')
    test_path = os.path.join(root_dir, 'data/test-00000-of-00001.parquet')
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    train_df['client'] = train_df['center'].map(ISIC_CENTER_TO_CLIENT)
    test_df['client'] = test_df['center'].map(ISIC_CENTER_TO_CLIENT)
    return train_df, test_df


def _load_isic_assignments(args):
    from datautil.clip.isic_split import load_split

    root_dir = os.path.join(args.root_dir, 'fed-isic2019')
    assignments, manifest, path = load_split(root_dir, getattr(args, 'isic_split_dir', None))
    if set(assignments.center) != set(range(6)):
        raise ValueError('ISIC benchmark requires the six original clients')
    if getattr(args, 'unseen_client', -1) not in range(-1, 6):
        raise ValueError('ISIC unseen_client must be -1 or 0..5')
    frames = []
    for source_split, raw in zip(('train', 'test'), _load_isic_parquet(root_dir)):
        raw = raw.copy()
        raw['source_split'] = source_split
        raw['source_row'] = np.arange(len(raw))
        frames.append(raw)
    raw = pd.concat(frames, ignore_index=True).set_index(['source_split', 'source_row'], verify_integrity=True)
    keys = pd.MultiIndex.from_frame(assignments[['source_split', 'source_row']])
    selected = raw.loc[keys].reset_index(drop=True)
    ids = selected.image.map(lambda image: os.path.splitext(os.path.basename(image['path']))[0])
    if not (ids.eq(assignments.image_id).all()
            and selected.label.eq(assignments.label).all()
            and selected.center.eq(assignments.center).all()):
        raise ValueError('ISIC manifest rows do not match the original images/labels/clients')
    assignments['image'] = selected.image
    assignments['client'] = assignments.center
    args.n_clients = 6
    args.num_classes = 8
    args.dataset_split_protocol = manifest['protocol']
    args.dataset_split_seed = manifest['split_seed']
    args.dataset_split_fingerprint = manifest['assignments_sha256']
    args.dataset_split_manifest = str(path)
    return assignments


def fed_isic2019(args):
    """Six clients, fixed cleaned lesion/content-disjoint 70/10/20 membership.

    All methods and training seeds use the same prepared CSVs. The held-out
    client's entire cleaned membership is used only for U, never train/validation.
    Original Parquet train/test columns are source locators, not new partitions.
    """
    frame = _load_isic_assignments(args)
    unseen_client = getattr(args, 'unseen_client', -1)
    trd, vad, ted = [], [], []
    unseen_data = None
    for cid in range(args.n_clients):
        local = frame[frame.client == cid]
        if cid == unseen_client:
            unseen_data = torch.utils.data.DataLoader(
                FedISIC2019Dataset(local, transform=ISIC_TEST_TRANSFORM),
                batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            for split, output, transform in (
                    ('train', trd, ISIC_TRAIN_TRANSFORM),
                    ('validation', vad, ISIC_TEST_TRANSFORM),
                    ('test', ted, ISIC_TEST_TRANSFORM)):
                dataset = FedISIC2019Dataset(local[local.split == split], transform=transform)
                output.append(torch.utils.data.DataLoader(
                    dataset, batch_size=args.batch, shuffle=split == 'train',
                    num_workers=4, pin_memory=True))
    args.unseen_data = unseen_data
    return trd, vad, ted
