"""Four-dataset VLM leave-one-out loading using the approved fixed QA manifests."""
import io
import os
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from datautil.vlm.vlm_split import ROOT, CLIENT_NAMES, load_fold
from util.common.randomness import json_seed_for as seed_for

N_VLM_CLIENTS = 3  # each of four outer folds trains on three visible datasets


class VQADataset(Dataset):
    """Three-field training samples; evaluation also carries the source answer type."""

    def __init__(self, records, img_dir=None, transform=None, return_answer_type=False):
        """
        records : list of dicts with keys: image (PIL or bytes or path), question, answer
        img_dir : if records['image'] is a filename, prepend this directory
        """
        self.records = records
        self.img_dir = img_dir
        self.transform = transform
        self.return_answer_type = return_answer_type

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]

        # ── load image ──
        img_field = rec['image']
        if isinstance(img_field, Image.Image):
            image = img_field.convert('RGB')
        elif isinstance(img_field, bytes):
            image = Image.open(io.BytesIO(img_field)).convert('RGB')
        elif isinstance(img_field, dict):
            # HuggingFace encoded image
            if 'bytes' in img_field and img_field['bytes']:
                image = Image.open(io.BytesIO(img_field['bytes'])).convert('RGB')
            else:
                image = Image.open(img_field['path']).convert('RGB')
        elif isinstance(img_field, str):
            # filename, prepend img_dir
            path = os.path.join(self.img_dir, img_field) if self.img_dir else img_field
            image = Image.open(path).convert('RGB')
        else:
            raise ValueError(f"Unknown image field type: {type(img_field)}")

        if self.transform is not None:
            image = self.transform(image)

        sample = (image, rec['question'], rec['answer'])
        if self.return_answer_type:
            kind = str(rec.get('answer_type', '')).upper()
            if kind not in ('OPEN', 'CLOSED'):
                raise ValueError(f"Missing or invalid answer_type for VQA record {rec.get('id', idx)}")
            return (*sample, kind)
        return sample


def vlm_collate_fn(batch):
    """Preserve answer types for evaluation without changing training batches."""
    width = len(batch[0])
    if width not in (3, 4) or any(len(sample) != width for sample in batch):
        raise ValueError('Inconsistent VQA sample fields')
    return tuple(list(column) for column in zip(*batch))


def fed_vqa_vlm(args):
    root = Path(getattr(args, 'root_dir', ROOT)).resolve()
    unseen = int(getattr(args, 'unseen_client_id', 0))
    sources, target, metadata = load_fold(root, getattr(args, 'split_dir', None), unseen)
    args.split_dir = str(Path(metadata['manifest']).parent)
    visible = metadata['visible_datasets']
    args.n_clients = len(visible)
    args.client_names = visible
    args.visible_client_ids = [CLIENT_NAMES.index(name) for name in visible]
    args.unseen_name = metadata['held_out_dataset']
    args.vlm_data_metadata = metadata
    args.vlm_split_sha256 = metadata['manifest_sha256']
    args.vlm_fold_sha256 = metadata['fold_sha256']
    args.vlm_split_protocol = metadata['protocol']
    args.train_sample_counts = [len(sources[name]['train']) for name in visible]

    def loader(rows, train=False, client=-1):
        return DataLoader(VQADataset(rows, img_dir=str(root), return_answer_type=not train), batch_size=args.batch,
            shuffle=train, drop_last=False, num_workers=0, collate_fn=vlm_collate_fn,
            generator=torch.Generator().manual_seed(seed_for(args.seed, 'vlm_data', unseen, client, train)))

    train = [loader(sources[name]['train'], True, i) for i, name in enumerate(visible)]
    validation = [loader(sources[name]['validation'], client=i) for i, name in enumerate(visible)]
    test = [loader(sources[name]['test'], client=i) for i, name in enumerate(visible)]
    args.unseen_data = loader(target)
    return train, validation, test
