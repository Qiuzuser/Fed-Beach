"""
Data loading for VLM federated experiments.

SLAKE  → 6 clients (location × modality natural partition)
VQA-RAD → unseen test set (A_U)

Client partition rules:
  C0: Lung + X-Ray
  C1: Abdomen + CT
  C2: Brain_Tissue/Brain + MRI
  C3: Lung/Chest* + CT
  C4: Abdomen+MRI, Pelvic+CT
  C5: Brain*/Neck + CT
  Lung + MRI is outside the existing six-group partition.
"""

import os
import io
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ─────────────────────── constants ───────────────────────

SLAKE_LABEL_NAMES = ['yes', 'no']   # placeholder – VLM outputs free text

# Client assignment: (location_set, modality)
_CLIENT_RULES = [
    # C0: Lung + X-Ray
    ({'Lung'}, 'X-Ray'),
    # C1: Abdomen + CT
    ({'Abdomen'}, 'CT'),
    # C2: Brain/Brain_Tissue + MRI
    ({'Brain', 'Brain_Tissue'}, 'MRI'),
    # C3: All chest-related + CT
    ({'Lung', 'Chest_lung', 'Chest_heart', 'Chest_mediastinal'}, 'CT'),
    # C4: Abdomen+MRI  and  Pelvic Cavity+CT
    ({'Abdomen'}, 'MRI'),          # partial – see _assign_client below
    # C5: Head/Neck CT
    ({'Brain_Tissue', 'Brain_Face', 'Neck'}, 'CT'),
]

CLIENT_NAMES = [
    'Chest X-Ray',
    'Abdomen CT',
    'Neuro MRI',
    'Chest CT',
    'Abdomen-Pelvic',
    'Head-Neck CT',
]

N_VLM_CLIENTS = 6


def _assign_client(location: str, modality: str) -> int:
    """Return client index for a (location, modality) pair, or -1 if unassigned."""
    # C0: Lung + X-Ray
    if location == 'Lung' and modality == 'X-Ray':
        return 0
    # C1: Abdomen + CT
    if location == 'Abdomen' and modality == 'CT':
        return 1
    # C2: Brain* + MRI
    if location in ('Brain', 'Brain_Tissue') and modality == 'MRI':
        return 2
    # C3: Chest CT (Lung+CT merged with smaller chest CT groups)
    if location in ('Lung', 'Chest_lung', 'Chest_heart', 'Chest_mediastinal') and modality == 'CT':
        return 3
    # C4: Abdomen+MRI  OR  Pelvic Cavity+CT
    if (location == 'Abdomen' and modality == 'MRI') or \
       (location == 'Pelvic Cavity' and modality == 'CT'):
        return 4
    # C5: Brain*/Neck CT
    if location in ('Brain_Tissue', 'Brain_Face', 'Neck') and modality == 'CT':
        return 5
    return -1   # Lung+MRI (62), Chest_mediastinal already captured above


# ─────────────────────── VQA dataset class ───────────────────────

class VQADataset(Dataset):
    """Generic VQA dataset: returns (PIL_image, question_str, answer_str)."""

    def __init__(self, records, img_dir=None, transform=None):
        """
        records : list of dicts with keys: image (PIL or bytes or path), question, answer
        img_dir : if records['image'] is a filename, prepend this directory
        """
        self.records = records
        self.img_dir = img_dir
        self.transform = transform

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

        return image, rec['question'], rec['answer']


def vlm_collate_fn(batch):
    """Collate (PIL_img, question, answer) tuples into a batch."""
    images, questions, answers = zip(*batch)
    return list(images), list(questions), list(answers)


# ─────────────────────── SLAKE loading ───────────────────────

def _slake_imgs_dir(root_dir: str) -> str:
    """Return path to extracted SLAKE imgs/ directory."""
    # After unzipping imgs.zip the structure is: root_dir/imgs/
    return os.path.join(root_dir, 'imgs')


def _load_slake_split(hf_dataset, img_dir: str, split_name: str, seed: int = 0):
    """Build per-client lists from a HuggingFace SLAKE split.

    Returns {client_id: [records]}  where each record is
    {'image': path_str, 'question': str, 'answer': str}.
    Both English and Chinese questions are retained in their original split.
    """
    client_records = {i: [] for i in range(N_VLM_CLIENTS)}
    unassigned = 0
    for item in hf_dataset:
        cid = _assign_client(item['location'], item['modality'])
        if cid < 0:
            unassigned += 1
            continue
        rec = {
            'image': item['img_name'],   # relative path under imgs/
            'question': item['question'],
            'answer': item['answer'],
        }
        client_records[cid].append(rec)
    if unassigned:
        print(f'[SLAKE {split_name}] {unassigned} records outside the six-client '
              'location/modality partition; no language filtering is applied')
    return client_records


def _read_arrow(path_glob: str):
    """Find and read an Arrow IPC stream file by glob pattern, return list of dicts."""
    import glob
    import pyarrow.ipc as ipc
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"No Arrow file found matching: {path_glob}")
    return ipc.open_stream(files[0]).read_all().to_pylist()


def fed_slake_vlm(args):
    """
    Load SLAKE for VLM federated experiments (reads local Arrow cache directly).

    Returns
    -------
    train_loaders  : list[DataLoader | None] (N_VLM_CLIENTS)
    val_loaders    : list[DataLoader | None]
    test_loaders   : list[DataLoader | None]
    """
    slake_root   = os.path.join(args.root_dir, 'SLAKE')
    vqarad_root  = os.path.join(args.root_dir, 'VQA-RAD')
    slake_img_dir = os.path.join(slake_root, 'imgs')

    if not os.path.isdir(slake_img_dir):
        raise FileNotFoundError(
            f"SLAKE imgs/ not found at {slake_img_dir}. "
            "Please unzip imgs.zip: unzip imgs.zip -d <slake_root>/"
        )

    # ── 直接读本地 Arrow 缓存，不依赖 datasets 库版本 ──────────────
    slake_cache  = os.path.join(slake_root,  'BoKelvin___slake',      'default', '0.0.0')
    vqarad_cache = os.path.join(vqarad_root, 'HongyiPeng___vqa-rad',  'default', '0.0.0')

    train_rows = _read_arrow(os.path.join(slake_cache,  '*', 'slake-train.arrow'))
    val_rows   = _read_arrow(os.path.join(slake_cache,  '*', 'slake-validation.arrow'))
    test_rows  = _read_arrow(os.path.join(slake_cache,  '*', 'slake-test.arrow'))

    train_records = _load_slake_split(train_rows, slake_img_dir, 'train',      args.seed)
    val_records   = _load_slake_split(val_rows,   slake_img_dir, 'validation', args.seed)
    test_records  = _load_slake_split(test_rows,  slake_img_dir, 'test',       args.seed)

    args.n_clients    = N_VLM_CLIENTS
    args.slake_img_dir = slake_img_dir

    trd, vad, ted = [], [], []
    for cid in range(N_VLM_CLIENTS):
        tr = VQADataset(train_records[cid], img_dir=slake_img_dir)
        va = VQADataset(val_records[cid],   img_dir=slake_img_dir)
        te = VQADataset(test_records[cid],  img_dir=slake_img_dir)

        trd.append(DataLoader(tr, batch_size=args.batch, shuffle=True,
                              num_workers=0, collate_fn=vlm_collate_fn,
                              pin_memory=False))
        vad.append(DataLoader(va, batch_size=args.batch, shuffle=False,
                              num_workers=0, collate_fn=vlm_collate_fn,
                              pin_memory=False))
        ted.append(DataLoader(te, batch_size=args.batch, shuffle=False,
                              num_workers=0, collate_fn=vlm_collate_fn,
                              pin_memory=False))

    # ── VQA-RAD：test + train 合并作为 A_U 不可见测试集 ───────────
    vqarad_test_rows  = _read_arrow(os.path.join(vqarad_cache, '*', 'vqa-rad-test.arrow'))
    vqarad_train_rows = _read_arrow(os.path.join(vqarad_cache, '*', 'vqa-rad-train.arrow'))
    vqarad_all = [
        {'image': r['image'], 'question': r['question'], 'answer': r['answer']}
        for r in vqarad_test_rows + vqarad_train_rows
    ]
    args.unseen_data = DataLoader(
        VQADataset(vqarad_all),
        batch_size=args.batch, shuffle=False,
        num_workers=0, collate_fn=vlm_collate_fn,
        pin_memory=False,
    )

    return trd, vad, ted


def print_slake_stats(args):
    """Print per-client data statistics."""
    slake_root    = os.path.join(args.root_dir, 'SLAKE')
    slake_img_dir = os.path.join(slake_root, 'imgs')
    slake_cache   = os.path.join(slake_root, 'BoKelvin___slake', 'default', '0.0.0')

    for split_name, pattern in [
        ('train', 'slake-train.arrow'),
        ('val',   'slake-validation.arrow'),
        ('test',  'slake-test.arrow'),
    ]:
        rows = _read_arrow(os.path.join(slake_cache, '*', pattern))
        recs = _load_slake_split(rows, slake_img_dir, split_name)
        print(f"\n{split_name}:")
        for cid, name in enumerate(CLIENT_NAMES):
            print(f"  C{cid} ({name}): {len(recs[cid])} samples")
