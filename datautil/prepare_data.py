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
import os
import glob

ImageFile.LOAD_TRUNCATED_IMAGES = True


def get_data(data_name):
    """Return the algorithm class with the given name."""
    datalist = {'officehome': 'img_union', 'pacs': 'img_union', 'vlcs': 'img_union', 'medmnist': 'medmnist',
                'medmnistA': 'medmnist', 'medmnistC': 'medmnist', 'pamap': 'pamap', 'covid': 'covid',
                'fed_isic2019': 'fed_isic2019', 'fed_gdr': 'fed_gdr',
                'fed_camelyon17': 'fed_camelyon17',
                'fed_covidxr': 'fed_covidxr'}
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
                'fed_isic2019': 'fed_isic2019_w', 'fed_gdr': 'fed_gdr_w',
                'fed_covidxr': 'fed_covidxr_w'}
    if datalist[data_name] not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(data_name))
    return globals()[datalist[data_name]]


# ───────────────────────── Fed-ISIC2019 ─────────────────────────

ISIC_LABEL_NAMES = [
    'Melanocytic nevi',
    'Melanoma',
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

    Data split for each client:
    - Original: 80% train, 20% test (from dataset)
    - Modified: From the 80% train, we split into:
        - 70% final train (87.5% of original train)
        - 10% validation (12.5% of original train)
        - 20% test (unchanged from original)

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
            # Participating clients: 70% train, 10% val, 20% test
            n_tr = len(tr_df)
            idx = np.arange(n_tr)
            np.random.seed(args.seed)
            np.random.shuffle(idx)

            # Split train into 87.5% train and 12.5% val (to get 70% and 10% of total)
            val_size = max(1, int(n_tr * 0.125))
            tr_idx = idx[val_size:]
            va_idx = idx[:val_size]

            train_ds = FedISIC2019Dataset(tr_df.iloc[tr_idx], transform=ISIC_TRAIN_TRANSFORM)
            val_ds = FedISIC2019Dataset(tr_df.iloc[va_idx], transform=ISIC_TEST_TRANSFORM)
            test_ds = FedISIC2019Dataset(te_df, transform=ISIC_TEST_TRANSFORM)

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
    split_file = root_dir + f'splits/{dataset_name}_{split}.txt'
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
            img_paths.append(root_dir + rel_path)
            labels.append(label)
    return img_paths, labels


def fed_gdr(args):
    """Load Fed-GDR dataset with 6 clients.

    Each client corresponds to one fundus dataset:
    0: APTOS, 1: DEEPDR, 2: FGADR, 3: IDRID, 4: MESSIDOR, 5: RLDR

    Data split for each client:
    - Original: 80% train (train.txt), 20% test (crossval.txt)
    - Modified: From the 80% train, we split into:
        - 70% final train (87.5% of original train)
        - 10% validation (12.5% of original train)
        - 20% test (unchanged, from crossval.txt)

    For Leave-One-Out evaluation:
    - Set args.unseen_client to specify which client is unseen (0-5)
    - Unseen client's data is not used for training
    - Unseen client's ALL data (train+test) is used for generalization test
    """
    root_dir = args.root_dir + 'FedGDR/FundusDG_mini/'

    n_clients = 6
    args.n_clients = n_clients
    args.num_classes = 5

    unseen_client = getattr(args, 'unseen_client', -1)

    trd, vad, ted = [], [], []
    unseen_data = None

    for cid, ds_name in enumerate(GDR_CLIENT_DATASETS):
        train_paths, train_labels = _load_gdr_split(root_dir, ds_name, 'train')
        test_paths, test_labels = _load_gdr_split(root_dir, ds_name, 'crossval')

        if cid == unseen_client:
            all_paths = train_paths + test_paths
            all_labels = train_labels + test_labels
            unseen_ds = FedGDRDataset(all_paths, all_labels, transform=GDR_TEST_TRANSFORM)
            unseen_data = torch.utils.data.DataLoader(
                unseen_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            n_tr = len(train_paths)
            idx = np.arange(n_tr)
            np.random.seed(args.seed)
            np.random.shuffle(idx)

            val_size = max(1, int(n_tr * 0.125))
            tr_idx = idx[val_size:]
            va_idx = idx[:val_size]

            tr_paths = [train_paths[i] for i in tr_idx]
            tr_labels = [train_labels[i] for i in tr_idx]
            va_paths = [train_paths[i] for i in va_idx]
            va_labels = [train_labels[i] for i in va_idx]

            train_ds = FedGDRDataset(tr_paths, tr_labels, transform=GDR_TRAIN_TRANSFORM)
            val_ds = FedGDRDataset(va_paths, va_labels, transform=GDR_TEST_TRANSFORM)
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
    root_dir = args.root_dir + 'FedGDR/FundusDG_mini/'
    args.num_classes = 5
    all_paths, all_labels = [], []
    for ds_name in GDR_CLIENT_DATASETS:
        paths, labels = _load_gdr_split(root_dir, ds_name, 'train')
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


def fed_camelyon17(args):
    """Load Fed-Camelyon17 dataset with 5 clients (hospitals).

    Each client corresponds to one hospital (center 0-4):
    0: RUMC, 1: UMCU, 2: RST, 3: CWZ, 4: LPON

    Uses WILDS split: split=0 as source (further split into train/val),
    split=1 as test.

    For Leave-One-Out evaluation:
    - Set args.unseen_client to specify which client is unseen (0-4)
    - Unseen client's ALL data is used for generalization test
    """
    root_dir = args.root_dir + 'camelyon17_v1.0/'

    n_clients = 5
    args.n_clients = n_clients
    args.num_classes = 2
    args.label_names = CAMELYON_LABEL_NAMES

    unseen_client = getattr(args, 'unseen_client', -1)

    meta_df = pd.read_csv(root_dir + 'metadata.csv', index_col=0)
    patches_dir = root_dir + 'patches/'

    def _build_paths(df):
        paths = []
        for _, row in df.iterrows():
            p = int(row['patient'])
            n = int(row['node'])
            x = int(row['x_coord'])
            y = int(row['y_coord'])
            fname = f'patches/patient_{p:03d}_node_{n}/patch_patient_{p:03d}_node_{n}_x_{x}_y_{y}.png'
            paths.append(root_dir + fname)
        return paths

    trd, vad, ted = [], [], []
    unseen_data = None

    for cid in range(n_clients):
        cdf = meta_df[meta_df['center'] == cid]
        train_df = cdf[cdf['split'] == 0]
        test_df = cdf[cdf['split'] == 1]

        if cid == unseen_client:
            all_df = pd.concat([train_df, test_df], ignore_index=True)
            all_paths = _build_paths(all_df)
            all_labels = all_df['tumor'].values.tolist()
            unseen_ds = FedCamelyon17Dataset(all_paths, all_labels, transform=CAMELYON_TEST_TRANSFORM)
            unseen_data = torch.utils.data.DataLoader(
                unseen_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            n_tr = len(train_df)
            idx = np.arange(n_tr)
            np.random.seed(args.seed)
            np.random.shuffle(idx)

            val_size = max(1, int(n_tr * 0.125))
            tr_idx = idx[val_size:]
            va_idx = idx[:val_size]

            tr_df = train_df.iloc[tr_idx]
            va_df = train_df.iloc[va_idx]

            tr_paths = _build_paths(tr_df)
            tr_labels = tr_df['tumor'].values.tolist()
            va_paths = _build_paths(va_df)
            va_labels = va_df['tumor'].values.tolist()
            te_paths = _build_paths(test_df)
            te_labels = test_df['tumor'].values.tolist()

            train_ds = FedCamelyon17Dataset(tr_paths, tr_labels, transform=CAMELYON_TRAIN_TRANSFORM)
            val_ds = FedCamelyon17Dataset(va_paths, va_labels, transform=CAMELYON_TEST_TRANSFORM)
            test_ds = FedCamelyon17Dataset(te_paths, te_labels, transform=CAMELYON_TEST_TRANSFORM)

            trd.append(torch.utils.data.DataLoader(
                train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True))
            vad.append(torch.utils.data.DataLoader(
                val_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))
            ted.append(torch.utils.data.DataLoader(
                test_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True))

    args.unseen_data = unseen_data

    return trd, vad, ted


def fed_camelyon17_w(args):
    root_dir = args.root_dir + 'camelyon17_v1.0/'
    args.num_classes = 2
    meta_df = pd.read_csv(root_dir + 'metadata.csv', index_col=0)
    train_df = meta_df[meta_df['split'] == 0]
    paths = []
    for _, row in train_df.iterrows():
        p = int(row['patient'])
        n = int(row['node'])
        x = int(row['x_coord'])
        y = int(row['y_coord'])
        paths.append(root_dir + f'patches/patient_{p:03d}_node_{n}/patch_patient_{p:03d}_node_{n}_x_{x}_y_{y}.png')
    labels = train_df['tumor'].values.tolist()
    return FedCamelyon17Dataset(paths, labels, transform=CAMELYON_TRAIN_TRANSFORM)


# ============================================================================
# Fed-COVID-XR + RSNA: 5 clients (heterogeneous label spaces)
# ============================================================================

COVIDXR_CLIENT_NAMES = ['QU', 'Pakistani', 'GZ', 'UMontreal', 'RSNA']

# Per-client label names (heterogeneous!)
COVIDXR_CLIENT_LABELS = [
    ['COVID-19', 'Non-COVID Pneumonia', 'Normal'],           # QU: 3 classes
    ['COVID', 'Lung Opacity', 'Normal', 'Viral Pneumonia'],  # Pakistani: 4 classes
    ['Normal', 'Pneumonia'],                                  # GZ: 2 classes
    ['COVID-19', 'Other Pneumonia', 'Normal'],               # UMontreal: 3 classes
    ['Normal', 'No Lung Opacity Not Normal', 'Lung Opacity'], # RSNA: 3 classes
]

# Global label union for server model evaluation
COVIDXR_GLOBAL_LABELS = [
    'COVID-19', 'Non-COVID Pneumonia', 'Normal',
    'Lung Opacity', 'Viral Pneumonia', 'Pneumonia',
    'No Lung Opacity Not Normal'
]

COVIDXR_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

COVIDXR_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])


class ImagePathDataset(Dataset):
    """Generic dataset that loads images from file paths with corresponding labels."""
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


def _load_qu_client(root_dir):
    """Load QU Lung Segmentation dataset (pre-split into Train/Val/Test).

    Labels: COVID-19->0, Non-COVID->1, Normal->2
    """
    base = os.path.join(root_dir, 'FL-COVID-XR', 'QU', 'Lung Segmentation Data',
                        'Lung Segmentation Data')
    label_map = {'COVID-19': 0, 'Non-COVID': 1, 'Normal': 2}

    splits = {}
    for split_name, folder in [('train', 'Train'), ('val', 'Val'), ('test', 'Test')]:
        paths, labels = [], []
        for class_name, label_id in label_map.items():
            pattern = os.path.join(base, folder, class_name, 'images', '*.png')
            files = sorted(glob.glob(pattern))
            paths.extend(files)
            labels.extend([label_id] * len(files))
        splits[split_name] = (paths, labels)

    return splits['train'], splits['val'], splits['test']


def _load_pakistani_client(root_dir, seed=0):
    """Load Pakistani COVID-19 Radiography dataset (no pre-split -> 80/10/10).

    Labels: COVID->0, Lung_Opacity->1, Normal->2, Viral Pneumonia->3
    """
    base = os.path.join(root_dir, 'FL-COVID-XR', 'Pakistani',
                        'COVID-19_Radiography_Dataset')
    label_map = {'COVID': 0, 'Lung_Opacity': 1, 'Normal': 2, 'Viral Pneumonia': 3}

    all_paths, all_labels = [], []
    for class_name, label_id in label_map.items():
        pattern = os.path.join(base, class_name, 'images', '*.png')
        files = sorted(glob.glob(pattern))
        all_paths.extend(files)
        all_labels.extend([label_id] * len(files))

    # Random 80/10/10 split
    n = len(all_paths)
    idx = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(idx)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    tr_idx = idx[:n_train]
    va_idx = idx[n_train:n_train + n_val]
    te_idx = idx[n_train + n_val:]

    train_data = ([all_paths[i] for i in tr_idx], [all_labels[i] for i in tr_idx])
    val_data = ([all_paths[i] for i in va_idx], [all_labels[i] for i in va_idx])
    test_data = ([all_paths[i] for i in te_idx], [all_labels[i] for i in te_idx])

    return train_data, val_data, test_data


def _load_gz_client(root_dir):
    """Load Guangzhou chest_xray dataset (pre-split into train/val/test).

    Labels: NORMAL->0, PNEUMONIA->1
    """
    base = os.path.join(root_dir, 'FL-COVID-XR', 'GZ', 'chest_xray', 'chest_xray')
    label_map = {'NORMAL': 0, 'PNEUMONIA': 1}

    splits = {}
    for split_name in ['train', 'val', 'test']:
        paths, labels = [], []
        for class_name, label_id in label_map.items():
            pattern = os.path.join(base, split_name, class_name, '*.jpeg')
            files = sorted(glob.glob(pattern))
            paths.extend(files)
            labels.extend([label_id] * len(files))
        splits[split_name] = (paths, labels)

    return splits['train'], splits['val'], splits['test']


def _load_umontreal_client(root_dir, seed=0):
    """Load UMontreal dataset from metadata.csv (random 80/10/10 split).

    Parse `finding` column:
      - Contains "COVID-19" -> label 0
      - "No Finding" -> label 2
      - All other pneumonia types -> label 1
      - Skip "todo", "Unknown"
    """
    meta_path = os.path.join(root_dir, 'FL-COVID-XR', 'UMontreal', 'metadata.csv')
    images_dir = os.path.join(root_dir, 'FL-COVID-XR', 'UMontreal', 'images')

    df = pd.read_csv(meta_path)

    all_paths, all_labels = [], []
    for _, row in df.iterrows():
        finding = str(row['finding']).strip()
        if finding.lower() in ('todo', 'unknown'):
            continue

        if 'COVID-19' in finding:
            label = 0
        elif finding == 'No Finding':
            label = 2
        else:
            label = 1  # Other pneumonia types

        filename = str(row['filename']).strip()
        img_path = os.path.join(images_dir, filename)
        all_paths.append(img_path)
        all_labels.append(label)

    # Random 80/10/10 split
    n = len(all_paths)
    idx = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(idx)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    tr_idx = idx[:n_train]
    va_idx = idx[n_train:n_train + n_val]
    te_idx = idx[n_train + n_val:]

    train_data = ([all_paths[i] for i in tr_idx], [all_labels[i] for i in tr_idx])
    val_data = ([all_paths[i] for i in va_idx], [all_labels[i] for i in va_idx])
    test_data = ([all_paths[i] for i in te_idx], [all_labels[i] for i in te_idx])

    return train_data, val_data, test_data


def _load_rsna_client(root_dir, seed=0):
    """Load RSNA Pneumonia Detection dataset (random 80/10/10 split).

    `class` column: "Normal"->0, "No Lung Opacity / Not Normal"->1, "Lung Opacity"->2
    Deduplicate by patientId (some patients have multiple bounding boxes).
    """
    meta_path = os.path.join(root_dir, 'RSNA', 'stage2_train_metadata.csv')
    images_dir = os.path.join(root_dir, 'RSNA', 'Training', 'Images')

    df = pd.read_csv(meta_path)

    # Deduplicate by patientId
    df = df.drop_duplicates(subset='patientId', keep='first')

    label_map = {'Normal': 0, 'No Lung Opacity / Not Normal': 1, 'Lung Opacity': 2}

    all_paths, all_labels = [], []
    for _, row in df.iterrows():
        class_name = str(row['class']).strip()
        if class_name not in label_map:
            continue
        label = label_map[class_name]
        patient_id = str(row['patientId']).strip()
        img_path = os.path.join(images_dir, patient_id + '.png')
        all_paths.append(img_path)
        all_labels.append(label)

    # Random 80/10/10 split
    n = len(all_paths)
    idx = np.arange(n)
    np.random.seed(seed)
    np.random.shuffle(idx)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    tr_idx = idx[:n_train]
    va_idx = idx[n_train:n_train + n_val]
    te_idx = idx[n_train + n_val:]

    train_data = ([all_paths[i] for i in tr_idx], [all_labels[i] for i in tr_idx])
    val_data = ([all_paths[i] for i in va_idx], [all_labels[i] for i in va_idx])
    test_data = ([all_paths[i] for i in te_idx], [all_labels[i] for i in te_idx])

    return train_data, val_data, test_data


def fed_covidxr(args):
    """Load Fed-COVID-XR + RSNA benchmark with 5 clients.

    Each client corresponds to one dataset with heterogeneous label spaces:
    0: QU (3 classes), 1: Pakistani (4 classes), 2: GZ (2 classes),
    3: UMontreal (3 classes), 4: RSNA (3 classes)

    For Leave-One-Out evaluation:
    - Set args.unseen_client to specify which client is unseen (0-4)
    - Unseen client's ALL data is used for generalization test
    """
    root_dir = args.root_dir

    n_clients = 5
    args.n_clients = n_clients
    args.num_classes = 4  # max across clients (Pakistani has 4)
    args.client_label_names = COVIDXR_CLIENT_LABELS
    args.global_label_names = COVIDXR_GLOBAL_LABELS
    args.label_names = COVIDXR_GLOBAL_LABELS

    unseen_client = getattr(args, 'unseen_client', -1)
    seed = getattr(args, 'seed', 0)

    # Load data for each client
    # Returns (train_data, val_data, test_data) where each is (paths, labels)
    client_loaders = [
        _load_qu_client(root_dir),
        _load_pakistani_client(root_dir, seed=seed),
        _load_gz_client(root_dir),
        _load_umontreal_client(root_dir, seed=seed),
        _load_rsna_client(root_dir, seed=seed),
    ]

    trd, vad, ted = [], [], []
    unseen_data = None

    for cid in range(n_clients):
        train_data, val_data, test_data = client_loaders[cid]
        train_paths, train_labels = train_data
        val_paths, val_labels = val_data
        test_paths, test_labels = test_data

        if cid == unseen_client:
            # Combine all data for generalization test
            all_paths = train_paths + val_paths + test_paths
            all_labels = train_labels + val_labels + test_labels
            unseen_ds = ImagePathDataset(all_paths, all_labels,
                                         transform=COVIDXR_TEST_TRANSFORM)
            unseen_data = torch.utils.data.DataLoader(
                unseen_ds, batch_size=args.batch, shuffle=False,
                num_workers=4, pin_memory=True)
            trd.append(None)
            vad.append(None)
            ted.append(None)
        else:
            train_ds = ImagePathDataset(train_paths, train_labels,
                                        transform=COVIDXR_TRAIN_TRANSFORM)
            val_ds = ImagePathDataset(val_paths, val_labels,
                                      transform=COVIDXR_TEST_TRANSFORM)
            test_ds = ImagePathDataset(test_paths, test_labels,
                                       transform=COVIDXR_TEST_TRANSFORM)

            trd.append(torch.utils.data.DataLoader(
                train_ds, batch_size=args.batch, shuffle=True,
                num_workers=4, pin_memory=True))
            vad.append(torch.utils.data.DataLoader(
                val_ds, batch_size=args.batch, shuffle=False,
                num_workers=4, pin_memory=True))
            ted.append(torch.utils.data.DataLoader(
                test_ds, batch_size=args.batch, shuffle=False,
                num_workers=4, pin_memory=True))

    args.unseen_data = unseen_data

    return trd, vad, ted


def fed_covidxr_w(args):
    """Return combined training dataset for all COVID-XR clients."""
    root_dir = args.root_dir
    seed = getattr(args, 'seed', 0)

    args.num_classes = 4
    args.label_names = COVIDXR_GLOBAL_LABELS

    client_loaders = [
        _load_qu_client(root_dir),
        _load_pakistani_client(root_dir, seed=seed),
        _load_gz_client(root_dir),
        _load_umontreal_client(root_dir, seed=seed),
        _load_rsna_client(root_dir, seed=seed),
    ]

    all_paths, all_labels = [], []
    for train_data, _, _ in client_loaders:
        all_paths.extend(train_data[0])
        all_labels.extend(train_data[1])

    return ImagePathDataset(all_paths, all_labels, transform=COVIDXR_TRAIN_TRANSFORM)
