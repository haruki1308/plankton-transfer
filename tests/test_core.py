"""Unit tests for the parts that do not need a GPU: taxonomy, indexing, metrics.

Run: python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plankton.indexing import balance_and_split, raw_label_for, scan_dataset  # noqa: E402
from plankton.metrics import classification_report, domain_gap, mmd_rbf, proxy_a_distance, recovery  # noqa: E402
from plankton.taxonomy import Taxonomy, shared_classes  # noqa: E402

TAX = Taxonomy.load(ROOT / "configs/taxonomy.yaml")


def test_taxonomy_examples():
    cases = {
        ("Chaetoceros", "whoi"): "Diatom", ("Guinardia_delicatula", "whoi"): "Diatom",
        ("dino30", "whoi"): "Dinoflagellate", ("Ciliate_mix", "whoi"): "Ciliate",
        ("detritus", "whoi"): "Detritus", ("mix", "whoi"): None,
        ("Calanoida", "zooscan"): "Copepoda", ("Chaetognatha", "zooscan"): "Chaetognatha",
        ("Appendicularia", "zooscan"): "Appendicularia",
        ("daphnia", "zoolake"): "Cladocera", ("keratella_cochlearis", "zoolake"): "Rotifera",
        ("nauplius", "zoolake"): "Copepoda", ("dirt", "zoolake"): "Detritus", ("filament", "zoolake"): None,
        ("copepod_cyclopoid_oithona", "ndsb"): "Copepoda", ("chaetognath_sagitta", "ndsb"): "Chaetognatha",
        ("diatom_chain_tube", "ndsb"): "Diatom", ("appendicularian_s_shape", "ndsb"): "Appendicularia",
    }
    for (raw, ds), want in cases.items():
        assert TAX.map(raw, ds) == want, (raw, TAX.map(raw, ds), want)


def test_shared_classes_order():
    assert shared_classes(["Copepoda", "Diatom", "Detritus"], ["Detritus", "Copepoda"]) == ["Copepoda", "Detritus"]


def test_scan_and_split(tmp_path):
    root = tmp_path / "zoolake"
    for cls, n in [("daphnia", 40), ("keratella_quadrata", 40), ("fish", 5)]:
        d = root / cls / "training_data"
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"{i}.jpeg").write_bytes(b"x")
    df, unmapped = scan_dataset("zoolake", root, TAX)
    assert set(df.label) == {"Cladocera", "Rotifera"} and unmapped == ["fish"]
    assert raw_label_for(root / "daphnia" / "training_data" / "1.jpeg", root) == "daphnia"
    out = balance_and_split(df, max_per_class=30, min_per_class=10,
                            fractions={"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    assert out.groupby("label").size().tolist() == [30, 30]
    assert set(out.split) == {"train", "val", "test"}


def test_metrics():
    y = np.array([0, 0, 1, 1, 2, 2])
    rep = classification_report(y, y, labels=[0, 1, 2])
    assert rep["accuracy"] == 1 and rep["macro_f1"] == 1
    g = domain_gap(0.9, 0.6)
    assert abs(g["delta_f1"] - 0.3) < 1e-9 and abs(g["relative_drop"] - 1 / 3) < 1e-9
    assert abs(recovery(0.6, 0.75, 0.9) - 0.5) < 1e-9


def test_domain_distances():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (300, 16))
    b = rng.normal(0, 1, (300, 16))
    c = rng.normal(3, 1, (300, 16))
    assert mmd_rbf(a, b) < mmd_rbf(a, c)
    assert proxy_a_distance(a, b) < 0.5 < proxy_a_distance(a, c)
