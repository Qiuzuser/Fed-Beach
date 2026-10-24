"""Metadata-preserving, deterministic loaders for the four approved VQA sources."""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from datautil.vlm.vlm_split import load_fold, CLIENT_NAMES
from util.vlm.protocol import seed_for


def language(row):
    value = row.get('language', row.get('source_record', {}).get('q_lang'))
    if value: return 'zh' if str(value).lower() in ('zh','cn','chinese','zh-cn') else 'en'
    return 'zh' if any('\u4e00' <= c <= '\u9fff' for c in row['question']) else 'en'


class Records(Dataset):
    def __init__(self, rows, root): self.rows, self.root = rows, Path(root)
    def __len__(self): return len(self.rows)
    def __getitem__(self, index):
        row = dict(self.rows[index])
        with Image.open(self.root / row['image']) as image: row['pil_image'] = image.convert('RGB')
        row['language'] = language(row)
        return row


def collate(rows): return rows


def loader(rows, args, client, round_idx=None):
    generator = torch.Generator().manual_seed(seed_for(args.seed, args.unseen, client, round_idx, 'unified_vlm'))
    return DataLoader(Records(rows, args.data_root), batch_size=args.micro_batch,
        shuffle=round_idx is not None, drop_last=False, num_workers=0, collate_fn=collate, generator=generator)


def load_data(args):
    sources, target, metadata = load_fold(args.data_root, args.split_dir, args.unseen)
    source = {CLIENT_NAMES.index(name): splits for name, splits in sources.items()}
    if args.smoke_samples:
        source = {cid: {s: rows[:args.smoke_samples] for s,rows in splits.items()} for cid,splits in source.items()}
        target = target[:args.smoke_samples]
    metadata['actual_train_counts'] = {cid: len(splits['train']) for cid,splits in source.items()}
    return source, target, metadata
