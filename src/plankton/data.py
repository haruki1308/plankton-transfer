"""PyTorch datasets and transforms."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics


class PadToSquare:
    """Pad to a square canvas so elongated organisms are not distorted.

    The fill colour is the median border value, which matches each instrument's
    background (dark for dark-field, light for scanners/shadowgraphs).
    """

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        arr = np.asarray(img.convert("L"))
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        fill = int(np.median(border))
        side = max(w, h)
        dw, dh = side - w, side - h
        pad = (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2)
        if img.mode == "RGB":
            return ImageOps.expand(img, pad, fill=(fill, fill, fill))
        return ImageOps.expand(img, pad, fill=fill)


def build_transforms(cfg: dict, train: bool):
    size = cfg["image"]["size"]
    ops = []
    if cfg["image"].get("grayscale", True):
        ops.append(T.Grayscale(num_output_channels=3))
    if cfg["image"].get("keep_aspect", True):
        ops.append(PadToSquare())
    if train:
        a = cfg["augment"]
        ops += [
            T.RandomResizedCrop(size, scale=tuple(a["scale"]), ratio=(0.9, 1.1)),
            T.RandomRotation(a["rotation"], fill=0),
        ]
        if a.get("hflip"):
            ops.append(T.RandomHorizontalFlip())
        if a.get("vflip"):
            ops.append(T.RandomVerticalFlip())
        bc = a.get("brightness_contrast", 0)
        if bc:
            ops.append(T.ColorJitter(brightness=bc, contrast=bc))
    else:
        ops.append(T.Resize((size, size)))
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


class PlanktonDataset(Dataset):
    def __init__(self, df: pd.DataFrame, class_to_idx: dict[str, int], transform):
        self.paths = df["path"].tolist()
        self.targets = [class_to_idx[c] for c in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i])
        img = img.convert("RGB") if img.mode not in ("L", "RGB") else img
        return self.transform(img), self.targets[i]


def load_index(cfg: dict, name: str) -> pd.DataFrame:
    path = Path(cfg["index_dir"]) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/prepare_data.py first")
    return pd.read_csv(path)


def make_loader(df, class_to_idx, cfg, train: bool, shuffle=None):
    ds = PlanktonDataset(df, class_to_idx, build_transforms(cfg, train))
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"],
                      shuffle=train if shuffle is None else shuffle,
                      num_workers=cfg["train"]["num_workers"], pin_memory=torch.cuda.is_available(),
                      drop_last=False)


def class_weights(df: pd.DataFrame, classes: list[str]) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    counts = df["label"].value_counts().reindex(classes).fillna(0).to_numpy(dtype=float)
    w = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    w = w / w[w > 0].mean()
    return torch.tensor(w, dtype=torch.float32)
