"""Scan raw dataset folders, harmonise labels and write split indexes.

Usage:  python scripts/prepare_data.py [--config configs/default.yaml]
Writes: data/index/<dataset>.csv, data/index/summary.csv, data/index/unmapped_<dataset>.txt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from plankton.indexing import balance_and_split, scan_dataset  # noqa: E402
from plankton.taxonomy import Taxonomy  # noqa: E402
from plankton.utils import ROOT, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tax = Taxonomy.load(ROOT / "configs/taxonomy.yaml")
    out = Path(cfg["index_dir"])
    out.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, meta in cfg["datasets"].items():
        root = Path(cfg["data_root"]) / meta["folder"]
        if not root.exists():
            print(f"[skip] {name}: {root} not found")
            continue
        df, unmapped = scan_dataset(name, root, tax)
        (out / f"unmapped_{name}.txt").write_text("\n".join(unmapped))
        print(f"{name}: {len(df)} mapped images, {len(unmapped)} unmapped raw classes")
        s = cfg["sampling"]
        df = balance_and_split(df, s["max_per_class"], s["min_per_class"], s["split"], cfg["seed"])
        df.to_csv(out / f"{name}.csv", index=False)
        counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)
        for label, row in counts.iterrows():
            summary.append({"dataset": name, "label": label, **row.to_dict()})
        print(counts)

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"Indexes written to {out}")


if __name__ == "__main__":
    main()
