"""Build CSV indexes of each dataset with harmonised labels and stratified splits.

Expected raw layout (any depth is fine; the *immediate parent folder* of an
image is taken as its raw class name):

    data/raw/whoi/2014/Chaetoceros/IFCB1_2014_..._00012.png
    data/raw/zooscan/Calanoida/12345.jpg
    data/raw/zoolake/daphnia/training_data/SPC....jpeg
    data/raw/ndsb/train/copepod_calanoid/12345.jpg

ZooLake keeps images in a `training_data` sub-folder inside each class; the
indexer handles that by skipping generic folder names (see GENERIC_DIRS).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .taxonomy import Taxonomy

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
GENERIC_DIRS = {"training_data", "images", "imgs", "train", "test", "data"}


def raw_label_for(path: Path, root: Path) -> str:
    """Nearest ancestor folder name that is not a generic container."""
    for parent in path.parents:
        if parent == root:
            break
        if parent.name.lower() not in GENERIC_DIRS and not parent.name.isdigit():
            return parent.name
    return "unknown"


def scan_dataset(name: str, root: Path, taxonomy: Taxonomy) -> tuple[pd.DataFrame, list[str]]:
    rows, unmapped = [], set()
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        raw = raw_label_for(p, root)
        label = taxonomy.map(raw, name)
        if label is None:
            unmapped.add(raw)
            continue
        rows.append({
    "path": p.relative_to(root.parents[2]).as_posix(),
    "dataset": name,
    "raw_label": raw,
    "label": label
})
    return pd.DataFrame(rows), sorted(unmapped)


def balance_and_split(df: pd.DataFrame, max_per_class: int, min_per_class: int,
                      fractions: dict, seed: int) -> pd.DataFrame:
    """Cap each class, drop rare classes, and assign stratified train/val/test splits."""
    rng = np.random.default_rng(seed)
    parts = []
    for label, g in df.groupby("label"):
        if len(g) < min_per_class:
            continue
        if len(g) > max_per_class:
            g = g.iloc[rng.choice(len(g), max_per_class, replace=False)]
        g = g.iloc[rng.permutation(len(g))].copy()
        n = len(g)
        n_tr = int(round(fractions["train"] * n))
        n_va = int(round(fractions["val"] * n))
        g["split"] = ["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va)
        parts.append(g)
    if not parts:
        return pd.DataFrame(columns=list(df.columns) + ["split"])
    return pd.concat(parts, ignore_index=True)
