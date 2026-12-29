import hashlib
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from .constants import AUS, IMAGENET_MEAN, IMAGENET_STD, VERTEX_INDEX


def stable_order(names):
    return sorted(range(len(names)), key=lambda i: hashlib.sha1(names[i].encode("utf-8")).hexdigest())


def read_signal(path, names, key):
    archive = np.load(path, allow_pickle=False)
    lookup = {name: i for i, name in enumerate(archive["names"].tolist())}
    return archive[key][[lookup[name] for name in names]]


class TrainDataset(Dataset):
    def __init__(self, cfg, name, domain):
        root = Path(cfg.data.root) / name
        table = pd.read_csv(root / "train.csv")
        limit = cfg.data.max_train.get(name)
        if limit and len(table) > limit:
            table = table.iloc[sorted(stable_order(table["image"].tolist())[:limit])]
        self.names = table["image"].tolist()
        self.labels = torch.tensor(table["label"].to_numpy(), dtype=torch.long)
        self.folder = root / "aligned"
        self.domain = domain
        self.size = cfg.data.image_size
        self.sigma = cfg.anchor.sigma
        self.points = read_signal(root / "signals" / "landmarks.npz", self.names, "points")[:, VERTEX_INDEX]
        au = read_signal(root / "signals" / f"au_{cfg.data.detector}.npz", self.names, "probabilities")
        self.au = torch.from_numpy(au.astype(np.float32))
        self.jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3)
        self.erase = T.RandomErasing(p=0.25, scale=(0.02, 0.2))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        image = Image.open(self.folder / self.names[index]).convert("RGB")
        points = torch.from_numpy(self.points[index].astype(np.float32))
        width, height = image.size
        top, left, crop_h, crop_w = T.RandomResizedCrop.get_params(image, scale=(0.8, 1.0), ratio=(0.9, 1.1))
        image = TF.resized_crop(image, top, left, crop_h, crop_w, [self.size, self.size])
        x = (points[..., 0] * width - left) / crop_w
        y = (points[..., 1] * height - top) / crop_h
        if random.random() < 0.5:
            image = TF.hflip(image)
            x = 1.0 - x
        image = TF.normalize(TF.to_tensor(self.jitter(image)), IMAGENET_MEAN, IMAGENET_STD)
        au = self.au[index]
        return {
            "image": self.erase(image),
            "label": self.labels[index],
            "domain": torch.tensor(self.domain),
            "au": torch.nan_to_num(au, nan=0.5),
            "au_mask": (~torch.isnan(au)).float(),
            "points": torch.stack([x, y], dim=-1),
            "sigma": torch.tensor([self.sigma * width / crop_w, self.sigma * height / crop_h]),
        }


class EvalDataset(Dataset):
    def __init__(self, cfg, name, split):
        root = Path(cfg.data.root) / name
        table = pd.read_csv(root / f"{split}.csv")
        self.names = table["image"].tolist()
        self.labels = table["label"].tolist()
        self.folder = root / "aligned"
        self.transform = T.Compose([T.Resize((cfg.data.image_size, cfg.data.image_size)), T.ToTensor(),
                                    T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        image = Image.open(self.folder / self.names[index]).convert("RGB")
        return self.transform(image), self.labels[index]


class DomainBatchSampler(Sampler):
    def __init__(self, datasets, batch_size, balanced):
        if batch_size % len(datasets):
            raise ValueError("batch size must be divisible by the number of source domains")
        self.datasets = datasets
        self.balanced = balanced
        self.per_domain = batch_size // len(datasets)
        self.offsets = np.cumsum([0] + [len(d) for d in datasets[:-1]]).tolist()
        self.steps = max(1, sum(len(d) for d in datasets) // batch_size)

    def __len__(self):
        return self.steps

    def draw(self, dataset, balanced, count):
        if balanced:
            frequency = torch.bincount(dataset.labels).clamp(min=1).double()
            return torch.multinomial(1.0 / frequency[dataset.labels], count, replacement=True)
        repeats = math.ceil(count / len(dataset))
        return torch.cat([torch.randperm(len(dataset)) for _ in range(repeats)])[:count]

    def __iter__(self):
        streams = [self.draw(d, b, self.steps * self.per_domain) + o
                   for d, b, o in zip(self.datasets, self.balanced, self.offsets)]
        for step in range(self.steps):
            window = slice(step * self.per_domain, (step + 1) * self.per_domain)
            yield torch.cat([stream[window] for stream in streams]).tolist()


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def build_train_loader(cfg):
    datasets = [TrainDataset(cfg, name, i) for i, name in enumerate(cfg.data.sources)]
    balanced = [name in cfg.data.class_balanced for name in cfg.data.sources]
    sampler = DomainBatchSampler(datasets, cfg.data.batch_size, balanced)
    loader = DataLoader(ConcatDataset(datasets), batch_sampler=sampler, num_workers=cfg.data.workers,
                        pin_memory=True, worker_init_fn=seed_worker, persistent_workers=cfg.data.workers > 0)
    au = torch.cat([d.au for d in datasets])
    labels = torch.cat([d.labels for d in datasets])
    return loader, au, labels


def build_eval_loader(cfg, name, split):
    return DataLoader(EvalDataset(cfg, name, split), batch_size=256, num_workers=cfg.data.workers, pin_memory=True)
