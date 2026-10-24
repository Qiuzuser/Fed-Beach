"""Seven-domain Nuclei semantic segmentation using an immutable split."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from datautil.sam.nuclei_split import CLIENTS, CLASS_NAMES, LABEL_PROTOCOL, load_split


class NucleiSegDataset(Dataset):
    label_protocol = LABEL_PROTOCOL

    def __init__(self, root, client, files):
        self.root = Path(root) / client
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        name = self.files[index]
        image = np.load(self.root / 'data_npy' / name, allow_pickle=False)
        label = np.load(self.root / 'label_npy' / name, allow_pickle=False)
        # PanNuke arrays are float64; never cast through uint8 (would truncate).
        image = torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32)).div_(255)
        label = torch.from_numpy(label.transpose(2, 0, 1).astype(np.float32))
        return image, label


def get_nuclei_loaders(args, unseen_client_id):
    if unseen_client_id not in range(len(CLIENTS)):
        raise ValueError('Nuclei unseen client must be 0..6')
    frame, manifest, path = load_split(args.data_root, getattr(args, 'split_dir', None))
    for attribute, key in (
        ('protocol', 'protocol'), ('fingerprint', 'assignments_sha256'), ('seed', 'split_seed'),
        ('patient_disjoint', 'patient_disjoint'), ('level', 'split_level'),
        ('patient_disjoint_clients', 'patient_disjoint_clients')):
        setattr(args, 'dataset_split_' + attribute, manifest[key])
    args.dataset_split_manifest = str(path)
    args.dataset_split_limitations = manifest['limitations']
    args.dataset_label_protocol = LABEL_PROTOCOL
    limit = getattr(args, 'smoke_samples', 8) if getattr(args, 'smoke', False) else None

    def loader(cid, split):
        local = frame[frame.client == CLIENTS[cid]]
        if split != 'all':
            local = local[local.split == split]
        files = sorted(local.filename)[:limit]
        train = split == 'train'
        return DataLoader(NucleiSegDataset(args.data_root, CLIENTS[cid], files),
                          batch_size=args.batch if train else args.eval_batch,
                          shuffle=train, drop_last=False, num_workers=args.num_workers,
                          pin_memory=str(args.device).startswith('cuda'),
                          generator=torch.Generator() if train else None)

    visible = [c for c in range(len(CLIENTS)) if c != unseen_client_id]
    return ({c: loader(c, 'train') for c in visible},
            {c: loader(c, 'validation') for c in visible},
            {c: loader(c, 'test') for c in visible}, loader(unseen_client_id, 'all'))
