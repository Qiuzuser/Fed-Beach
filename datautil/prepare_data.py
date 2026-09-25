import os
import hashlib
import json
import torch
import torchvision.transforms as transforms
import numpy as np
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader
from torch.utils.data import Dataset
from datautil.datasplit import getdataloader
from PIL import ImageFile, Image
import pandas as pd
import io

ImageFile.LOAD_TRUNCATED_IMAGES = True


def get_data(data_name):
    """Return the algorithm class with the given name."""
    datalist = {'officehome': 'img_union', 'pacs': 'img_union', 'vlcs': 'img_union', 'medmnist': 'medmnist',
                'medmnistA': 'medmnist', 'medmnistC': 'medmnist', 'pamap': 'pamap', 'covid': 'covid',
                'fed_isic2019': 'fed_isic2019', 'fed_gdr': 'fed_gdr',
                'fed_camelyon17': 'fed_camelyon17', 'fed_covidxr': 'fed_covidxr'}
    if datalist[data_name] not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(data_name))
    return globals()[datalist[data_name]]


def gettransforms():
    transform_train = transforms.Compose([
        transforms.Resize([256, 256]),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation((-30, 30)),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.Resize([256, 256]),
        transforms.ToTensor(),
    ])
    return transform_train, transform_test


class mydataset(object):
    def __init__(self, args):
        self.x = None
        self.targets = None
        self.dataset = None
        self.transform = None
        self.target_transform = None
        self.loader = None
        self.args = args

    def target_trans(self, y):
        if self.target_transform is not None:
            return self.target_transform(y)
        else:
            return y

    def input_trans(self, x):
        if self.transform is not None:
            return self.transform(x)
        else:
            return x

    def __getitem__(self, index):
        x = self.input_trans(self.loader(self.x[index]))
        ctarget = self.target_trans(self.targets[index])
        return x, ctarget

    def __len__(self):
        return len(self.targets)


class ImageDataset(mydataset):
    def __init__(self, args, dataset, root_dir, domain_name):
        super(ImageDataset, self).__init__(args)
        self.imgs = ImageFolder(root_dir+domain_name).imgs
        self.domain_num = 0
        self.dataset = dataset
        imgs = [item[0] for item in self.imgs]
        labels = [item[1] for item in self.imgs]
        self.targets = np.array(labels)
        transform, _ = gettransforms()
        target_transform = None
        self.transform = transform
        self.target_transform = target_transform
        self.loader = default_loader
        self.pathx = imgs
        self.x = self.pathx


class MedMnistDataset(Dataset):
    def __init__(self, filename='', transform=None):
        self.data = np.load(filename+'xdata.npy')
        self.targets = np.load(filename+'ydata.npy')
        self.targets = np.squeeze(self.targets)
        self.transform = transform

        self.data = torch.Tensor(self.data)
        self.data = torch.unsqueeze(self.data, dim=1)

    def __len__(self):
        self.filelength = len(self.targets)
        return self.filelength

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class PamapDataset(Dataset):
    def __init__(self, filename='../data/pamap/', transform=None):
        self.data = np.load(filename+'x.npy')
        self.targets = np.load(filename+'y.npy')
        self.select_class()
        self.transform = transform
        self.data = torch.unsqueeze(torch.Tensor(self.data), dim=1)
        self.data = torch.einsum('bxyz->bzxy', self.data)

    def select_class(self):
        xiaochuclass = [0, 5, 12]
        index = []
        for ic in xiaochuclass:
            index.append(np.where(self.targets == ic)[0])
        index = np.hstack(index)
        allindex = np.arange(len(self.targets))
        allindex = np.delete(allindex, index)
        self.targets = self.targets[allindex]
        self.data = self.data[allindex]
        ry = np.unique(self.targets)
        ry2 = {}
        for i in range(len(ry)):
            ry2[ry[i]] = i
        for i in range(len(self.targets)):
            self.targets[i] = ry2[self.targets[i]]

    def __len__(self):
        self.filelength = len(self.targets)
        return self.filelength

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class CovidDataset(Dataset):
    def __init__(self, filename='../data/covid19/', transform=None):
        self.data = np.load(filename+'xdata.npy')
        self.targets = np.load(filename+'ydata.npy')
        self.targets = np.squeeze(self.targets)
        self.transform = transform
        self.data = torch.Tensor(self.data)
        self.data = torch.einsum('bxyz->bzxy', self.data)

    def __len__(self):
        self.filelength = len(self.targets)
        return self.filelength

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


def getfeadataloader(args):
    trl, val, tel = [], [], []
    trd, vad, ted = [], [], []
    for item in args.domains:
        data = ImageDataset(args, args.dataset,
                            args.root_dir+args.dataset+'/', item)
        l = len(data)
        index = np.arange(l)
        np.random.seed(args.seed)
        np.random.shuffle(index)
        l1, l2, l3 = int(l*args.datapercent), int(l *
                                                  args.datapercent), int(l*0.2)
        trl.append(torch.utils.data.Subset(data, index[:l1]))
        val.append(torch.utils.data.Subset(data, index[l1:l1+l2]))
        tel.append(torch.utils.data.Subset(data, index[l1+l2:l1+l2+l3]))
        _, target_transform = gettransforms()
        val[-1].transform = target_transform
        tel[-1].transform = target_transform
        trd.append(torch.utils.data.DataLoader(
            trl[-1], batch_size=args.batch, shuffle=True))
        vad.append(torch.utils.data.DataLoader(
            val[-1], batch_size=args.batch, shuffle=False))
        ted.append(torch.utils.data.DataLoader(
            tel[-1], batch_size=args.batch, shuffle=False))
    return trd, vad, ted


def img_union(args):
    return getfeadataloader(args)


def getlabeldataloader(args, data):
    trl, val, tel = getdataloader(args, data)
    trd, vad, ted = [], [], []
    for i in range(len(trl)):
        trd.append(torch.utils.data.DataLoader(
            trl[i], batch_size=args.batch, shuffle=True))
        vad.append(torch.utils.data.DataLoader(
            val[i], batch_size=args.batch, shuffle=False))
        ted.append(torch.utils.data.DataLoader(
            tel[i], batch_size=args.batch, shuffle=False))
    return trd, vad, ted


def medmnist(args):
    data = MedMnistDataset(args.root_dir+args.dataset+'/')
    trd, vad, ted = getlabeldataloader(args, data)
    args.num_classes = 11
    return trd, vad, ted


def pamap(args):
    data = PamapDataset(args.root_dir+'pamap/')
    trd, vad, ted = getlabeldataloader(args, data)
    args.num_classes = 10
    return trd, vad, ted


def covid(args):
    data = CovidDataset(args.root_dir+'covid19/')
    trd, vad, ted = getlabeldataloader(args, data)
    args.num_classes = 4
    return trd, vad, ted


class combinedataset(mydataset):
    def __init__(self, datal, args):
        super(combinedataset, self).__init__(args)

        self.x = np.hstack([np.array(item.x) for item in datal])
        self.targets = np.hstack([item.targets for item in datal])
        s = ''
        for item in datal:
            s += item.dataset+'-'
        s = s[:-1]
        self.dataset = s
        self.transform = datal[0].transform
        self.target_transform = datal[0].target_transform
        self.loader = datal[0].loader


def getwholedataset(args):
    datal = []
    for item in args.domains:
        datal.append(ImageDataset(args, args.dataset,
                     args.root_dir+args.dataset+'/', item))
    # data=torch.utils.data.ConcatDataset(datal)
    data = combinedataset(datal, args)
    return data


def img_union_w(args):
    return getwholedataset(args)


def medmnist_w(args):
    data = MedMnistDataset(args.root_dir+args.dataset+'/')
    args.num_classes = 11
    return data


def pamap_w(args):
    data = PamapDataset(args.root_dir+'pamap/')
    args.num_classes = 10
    return data


def covid_w(args):
    data = CovidDataset(args.root_dir+'covid19/')
    args.num_classes = 4
    return data


def get_whole_dataset(data_name):
    datalist = {'officehome': 'img_union_w', 'pacs': 'img_union_w', 'vlcs': 'img_union_w', 'medmnist': 'medmnist_w',
                'medmnistA': 'medmnist_w', 'medmnistC': 'medmnist_w', 'pamap': 'pamap_w', 'covid': 'covid_w',
                'fed_isic2019': 'fed_isic2019_w', 'fed_gdr': 'fed_gdr_w', 'fed_covidxr': 'fed_covidxr_w'}
    if datalist[data_name] not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(data_name))
    return globals()[datalist[data_name]]


# ───────────────────────── Fed-ISIC2019 ─────────────────────────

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
    train_path = root_dir + 'data/train-00000-of-00001.parquet'
    test_path = root_dir + 'data/test-00000-of-00001.parquet'
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    train_df['client'] = train_df['center'].map(ISIC_CENTER_TO_CLIENT)
    test_df['client'] = test_df['center'].map(ISIC_CENTER_TO_CLIENT)
    return train_df, test_df


def fed_isic2019(args):
    """Load Fed-ISIC2019 dataset with 6 clients.

    Data split for each participating client:
    - Original: 80% train, 20% test (from dataset)
    - Keep the original training split intact.
    - Shuffle the original test split with args.seed and divide it equally
      into validation and test (approximately 80% / 10% / 10% overall).
    - For an odd test-split size, the extra sample stays in the final test set.

    For Leave-One-Out evaluation:
    - Set args.unseen_client to specify which client is unseen (0-5)
    - Unseen client's data is not used for training
    - Unseen client's ALL data (train+test) is used for generalization test
    """
    root_dir = args.root_dir + 'fed-isic2019/'
    train_df, test_df = _load_isic_parquet(root_dir)

    n_clients = 6  # Fixed to 6 clients
    args.n_clients = n_clients
    args.num_classes = 8
    args.dataset_split_protocol = 'isic2019_train80_test_halves_v1'

    # Get unseen client index (for Leave-One-Out)
    unseen_client = getattr(args, 'unseen_client', -1)

    trd, vad, ted = [], [], []
    unseen_data = None  # Store unseen client's all data for generalization test

    for cid in range(n_clients):
        tr_df = train_df[train_df['client'] == cid]
        te_df = test_df[test_df['client'] == cid]

        if cid == unseen_client:
            # Unseen client: combine all data for generalization test
            all_df = pd.concat([tr_df, te_df], ignore_index=True)
            unseen_data = torch.utils.data.DataLoader(
                FedISIC2019Dataset(all_df, transform=ISIC_TEST_TRANSFORM),
                batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            # Add empty loaders for unseen client (not used in training)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            # Preserve all original training samples; split only official test.
            idx = np.random.RandomState(args.seed).permutation(len(te_df))
            val_size = len(te_df) // 2
            va_idx = idx[:val_size]
            te_idx = idx[val_size:]

            train_ds = FedISIC2019Dataset(tr_df, transform=ISIC_TRAIN_TRANSFORM)
            val_ds = FedISIC2019Dataset(te_df.iloc[va_idx], transform=ISIC_TEST_TRANSFORM)
            test_ds = FedISIC2019Dataset(te_df.iloc[te_idx], transform=ISIC_TEST_TRANSFORM)

            trd.append(torch.utils.data.DataLoader(
                train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True))
            vad.append(torch.utils.data.DataLoader(
                val_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))
            ted.append(torch.utils.data.DataLoader(
                test_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))

    # Store unseen data in args for later use
    args.unseen_data = unseen_data

    return trd, vad, ted


def fed_isic2019_w(args):
    root_dir = args.root_dir + 'fed-isic2019/'
    train_df, _ = _load_isic_parquet(root_dir)
    args.num_classes = 8
    return FedISIC2019Dataset(train_df, transform=ISIC_TRAIN_TRANSFORM)


# ───────────────────────── Fed-GDR ─────────────────────────

GDR_LABEL_NAMES = [
    'no diabetic retinopathy',
    'mild non-proliferative diabetic retinopathy',
    'moderate non-proliferative diabetic retinopathy',
    'severe non-proliferative diabetic retinopathy',
    'proliferative diabetic retinopathy',
]

# 6 clients used in experiments (from the 8 available datasets)
GDR_CLIENT_DATASETS = ['APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR']
GDR_SPLIT_PROTOCOL = 'gdr_official_train_crossval_halves_v1'
GDR_SPLIT_SEED = 0

GDR_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

GDR_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])


class FedGDRDataset(Dataset):
    """Dataset for FedGDR loaded from split txt files.

    Each line in the split file: relative_path label_id
    e.g. "APTOS/nodr/08ee569d4721.png 0"
    """
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx]


def _load_gdr_split(root_dir, dataset_name, split='train'):
    """Load image paths and labels from a GDR split file."""
    split_file = os.path.join(root_dir, 'splits', f'{dataset_name}_{split}.txt')
    img_paths = []
    labels = []
    with open(split_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(' ', 1)
            rel_path = parts[0]
            label = int(parts[1])
            img_paths.append(os.path.normpath(os.path.join(root_dir, rel_path)))
            labels.append(label)
    return img_paths, labels


def _load_gdr_partitions(args):
    """Keep official train intact; stratify crossval into fixed val/test halves.

    The lists establish image-path isolation, not patient/content isolation.
    Split seed is independent of training seeds and held-out client selection.
    """
    from sklearn.model_selection import train_test_split

    root_dir = os.path.join(args.root_dir, 'FedGDR', 'FundusDG_mini')
    args.n_clients = len(GDR_CLIENT_DATASETS)
    args.num_classes = len(GDR_LABEL_NAMES)
    unseen_client = getattr(args, 'unseen_client', -1)
    if unseen_client not in range(-1, args.n_clients):
        raise ValueError('GDR unseen_client must be -1 or 0..5')
    partitions, membership, source_files = [], [], []
    for name in GDR_CLIENT_DATASETS:
        train = _load_gdr_split(root_dir, name, 'train')
        crossval = _load_gdr_split(root_dir, name, 'crossval')
        tr_paths, tr_labels = train
        cv_paths, cv_labels = crossval
        if not tr_paths or not cv_paths:
            raise ValueError(f'{name}: official train and crossval must be nonempty')
        if len(set(tr_paths)) != len(tr_paths) or len(set(cv_paths)) != len(cv_paths):
            raise ValueError(f'{name}: duplicate image paths in official split lists')
        if set(tr_paths) & set(cv_paths):
            raise ValueError(f'{name}: official train/crossval image paths overlap')
        if not set(tr_labels + cv_labels) <= set(range(args.num_classes)):
            raise ValueError(f'{name}: GDR labels must be integers 0..4')

        # Canonical ordering keeps membership stable if a crossval list is reordered.
        ordered = sorted(zip(cv_paths, cv_labels))
        try:
            val_indices, test_indices = train_test_split(
                np.arange(len(ordered)), test_size=0.5, random_state=GDR_SPLIT_SEED,
                stratify=[label for _, label in ordered])
        except ValueError as error:
            raise ValueError(f'{name}: cannot stratify official crossval into two halves: {error}') from error

        def subset(indices):
            rows = [ordered[i] for i in sorted(indices)]
            return [p for p, _ in rows], [label for _, label in rows]

        split = (train, subset(val_indices), subset(test_indices))
        partitions.append(split)
        membership.append((name, [
            [(os.path.relpath(path, root_dir), label) for path, label in zip(paths, labels)]
            for paths, labels in split]))
        source_files.extend(os.path.join(root_dir, 'splits', f'{name}_{kind}.txt')
                            for kind in ('train', 'crossval'))

    args.dataset_split_protocol = GDR_SPLIT_PROTOCOL
    args.dataset_split_seed = GDR_SPLIT_SEED
    args.dataset_split_fingerprint = hashlib.sha256(
        json.dumps(membership, separators=(',', ':')).encode('utf-8')).hexdigest()
    args.gdr_source_split_files = source_files
    return partitions


def fed_gdr(args):
    """Six GDRBench clients with official train and fixed crossval halves.

    Approximate image proportions: train/validation/test = 80/10/10.
    The original source-domain validation pool (crossval.txt) supplies both
    validation and local test data. A held-out client uses all its images for U.
    """
    partitions = _load_gdr_partitions(args)
    unseen_client = getattr(args, 'unseen_client', -1)

    trd, vad, ted = [], [], []
    unseen_data = None

    for cid, (train, validation, test) in enumerate(partitions):
        train_paths, train_labels = train
        val_paths, val_labels = validation
        test_paths, test_labels = test

        if cid == unseen_client:
            all_paths = train_paths + val_paths + test_paths
            all_labels = train_labels + val_labels + test_labels
            unseen_ds = FedGDRDataset(all_paths, all_labels, transform=GDR_TEST_TRANSFORM)
            unseen_data = torch.utils.data.DataLoader(
                unseen_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            train_ds = FedGDRDataset(train_paths, train_labels, transform=GDR_TRAIN_TRANSFORM)
            val_ds = FedGDRDataset(val_paths, val_labels, transform=GDR_TEST_TRANSFORM)
            test_ds = FedGDRDataset(test_paths, test_labels, transform=GDR_TEST_TRANSFORM)

            trd.append(torch.utils.data.DataLoader(
                train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True))
            vad.append(torch.utils.data.DataLoader(
                val_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))
            ted.append(torch.utils.data.DataLoader(
                test_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))

    args.unseen_data = unseen_data

    return trd, vad, ted


def fed_gdr_w(args):
    """Pool only official training images from visible GDR clients."""
    partitions = _load_gdr_partitions(args)
    unseen_client = getattr(args, 'unseen_client', -1)
    all_paths, all_labels = [], []
    for cid, (train, _, _) in enumerate(partitions):
        if cid == unseen_client:
            continue
        paths, labels = train
        all_paths.extend(paths)
        all_labels.extend(labels)
    return FedGDRDataset(all_paths, all_labels, transform=GDR_TRAIN_TRANSFORM)


# ============================================================================
# Fed-Camelyon17 (WILDS): 5 clients (hospitals), 2 classes (tumor/normal)
# ============================================================================

CAMELYON_LABEL_NAMES = ['normal', 'tumor']

CAMELYON_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

CAMELYON_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])


class FedCamelyon17Dataset(Dataset):
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def _load_camelyon17_assignments(args):
    from datautil.camelyon_split import load_split

    root_dir = os.path.join(args.root_dir, 'camelyon17_v1.0')
    frame, manifest, manifest_path = load_split(root_dir, getattr(args, 'camelyon_split_dir', None))
    if set(frame.center) != set(range(5)):
        raise ValueError('CAMELYON17 must have hospitals 0..4')
    args.n_clients = 5
    args.num_classes = 2
    args.label_names = CAMELYON_LABEL_NAMES
    args.dataset_split_protocol = manifest['protocol']
    args.dataset_split_fingerprint = manifest['assignments_sha256']
    args.dataset_split_manifest = str(manifest_path)
    return root_dir, frame


def _camelyon17_dataset(root_dir, frame, transform):
    dataset = FedCamelyon17Dataset(
        [os.path.join(root_dir, path) for path in frame.relative_path],
        frame.tumor.tolist(), transform=transform)
    dataset.patient_ids = frame.patient.tolist()
    dataset.sample_ids = frame.sample_id.tolist()
    dataset.rgb_sha256 = frame.rgb_sha256.tolist()
    return dataset


def fed_camelyon17(args):
    """Five hospitals with a fixed, audited patient-disjoint 80/10/10 target.

    Preparation must have created the manifest before training. All methods,
    training seeds and folds reuse it; the original WILDS split is not used.
    A held-out hospital contributes all its images to U and none to train/val.
    """
    root_dir, frame = _load_camelyon17_assignments(args)
    unseen_client = getattr(args, 'unseen_client', -1)
    if unseen_client not in range(-1, 5):
        raise ValueError('unseen_client must be -1 or 0..4')
    trd, vad, ted = [], [], []
    unseen_data = None

    for cid in range(args.n_clients):
        cdf = frame[frame.center == cid]
        if cid == unseen_client:
            unseen_ds = _camelyon17_dataset(root_dir, cdf, CAMELYON_TEST_TRANSFORM)
            unseen_data = torch.utils.data.DataLoader(
                unseen_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
            print(f'[Camelyon17 hospital {cid}] unseen={len(cdf)}; no training/validation')
        else:
            sizes = []
            for split, loaders, transform in (
                    ('train', trd, CAMELYON_TRAIN_TRANSFORM),
                    ('validation', vad, CAMELYON_TEST_TRANSFORM),
                    ('test', ted, CAMELYON_TEST_TRANSFORM)):
                dataset = _camelyon17_dataset(root_dir, cdf[cdf.split == split], transform)
                loaders.append(torch.utils.data.DataLoader(
                    dataset, batch_size=args.batch, shuffle=split == 'train', num_workers=4, pin_memory=True))
                sizes.append(len(dataset))
            print(f'[Camelyon17 hospital {cid}] train={sizes[0]}, validation={sizes[1]}, test={sizes[2]}')
    args.unseen_data = unseen_data
    return trd, vad, ted


def fed_camelyon17_w(args):
    """Pooled training helper: same manifest, excluding the held-out hospital."""
    root_dir, frame = _load_camelyon17_assignments(args)
    unseen_client = getattr(args, 'unseen_client', -1)
    if unseen_client not in range(-1, 5):
        raise ValueError('unseen_client must be -1 or 0..4')
    train = frame[(frame.split == 'train') & (frame.center != unseen_client)]
    return _camelyon17_dataset(root_dir, train, CAMELYON_TRAIN_TRANSFORM)

# ============================================================
# FL-COVID-XR + RSNA: Label-Heterogeneous Federated Benchmark
# ============================================================

from datautil.covidxr_split import CLIENTS as _CXR_CLIENTS, LABELS as _CXR_LABELS, GLOBAL_LABELS as _CXR_GLOBAL_LABELS

COVIDXR_CLIENT_NAMES = list(_CXR_CLIENTS)
COVIDXR_CLIENT_LABELS = [list(labels) for labels in _CXR_LABELS]
COVIDXR_GLOBAL_LABELS = list(_CXR_GLOBAL_LABELS)

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

COVIDXR_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(_CLIP_MEAN, _CLIP_STD),
])

COVIDXR_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(_CLIP_MEAN, _CLIP_STD),
])


class CovidXRDataset(torch.utils.data.Dataset):
    def __init__(self, img_paths, labels, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def _load_covidxr_assignments(args):
    from datautil.covidxr_split import load_split

    root = os.path.join(args.root_dir, 'FL-COVID-XR')
    split_dir = getattr(args, 'covidxr_split_dir', None)
    if split_dir is not None:
        import json
        from pathlib import Path
        from datautil.covidxr_shared5 import load_shared5, PROTOCOL, RELEASED_PROTOCOL
        protocol = json.loads((Path(split_dir) / 'manifest.json').read_text()).get('protocol')
        if protocol in (PROTOCOL, RELEASED_PROTOCOL):
            frame, manifest, path = load_shared5(
                root, split_dir, getattr(args, 'covidxr_allow_qu_unidentified', False))
        else:
            frame, manifest, path = load_split(root, split_dir)
    else:
        frame, manifest, path = load_split(root)
    client_labels = manifest.get('client_labels', COVIDXR_CLIENT_LABELS)
    global_labels = manifest.get('global_labels', COVIDXR_GLOBAL_LABELS)
    args.n_clients = len(COVIDXR_CLIENT_NAMES)
    args.num_classes = len(global_labels)
    args.client_label_names = client_labels
    args.global_label_names = global_labels
    args.label_names = global_labels
    args.dataset_split_protocol = manifest['protocol']
    args.dataset_split_seed = manifest['split_seed']
    args.dataset_split_fingerprint = manifest['assignments_sha256']
    args.dataset_split_manifest = str(path)
    if getattr(args, 'unseen_client', -1) not in range(-1, args.n_clients):
        raise ValueError('COVIDXR unseen_client must be -1 or 0..3')
    return root, frame


def _covidxr_dataset(root, frame, transform, global_labels=False):
    labels = ([
        COVIDXR_GLOBAL_LABELS.index(COVIDXR_CLIENT_LABELS[int(cid)][int(label)])
        for cid, label in zip(frame.client, frame.label)
    ] if global_labels and 'global_label' not in frame else
              frame.global_label.astype(int).tolist() if global_labels else frame.label.astype(int).tolist())
    dataset = CovidXRDataset(
        [os.path.join(root, p) for p in frame.relative_path], labels, transform=transform)
    dataset.patient_ids = frame.patient_key.tolist()
    dataset.group_ids = frame.group_id.tolist()
    dataset.sample_ids = frame.sample_id.tolist()
    return dataset


def fed_covidxr(args):
    """Four audited clients; fixed group splits and all retained target images for U."""
    from datautil.covidxr_split import SPLITS

    root, frame = _load_covidxr_assignments(args)
    groups = [[], [], []]
    args.unseen_data = None
    for cid in range(args.n_clients):
        local = frame[frame.client == cid]
        if cid == getattr(args, 'unseen_client', -1):
            args.unseen_data = torch.utils.data.DataLoader(
                _covidxr_dataset(root, local, COVIDXR_TEST_TRANSFORM),
                batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            for group in groups:
                group.append(None)
            continue
        for group, split in zip(groups, SPLITS):
            training = split == 'train'
            dataset = _covidxr_dataset(
                root, local[local.split == split],
                COVIDXR_TRAIN_TRANSFORM if training else COVIDXR_TEST_TRANSFORM)
            group.append(torch.utils.data.DataLoader(
                dataset, batch_size=args.batch, shuffle=training, num_workers=4, pin_memory=True))
    return tuple(groups)


def fed_covidxr_w(args):
    """Pool visible training records with explicit canonical label remapping."""
    root, frame = _load_covidxr_assignments(args)
    selected = frame[(frame.split == 'train') & (frame.client != getattr(args, 'unseen_client', -1))]
    return _covidxr_dataset(root, selected, COVIDXR_TRAIN_TRANSFORM, global_labels=True)
