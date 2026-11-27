"""Feature-space analysis of domain shift between datasets.

For a backbone (ImageNet-pretrained, no plankton training, so it is a neutral
feature space) we extract features for every dataset's test split and compute:
  * pairwise MMD^2 (RBF kernel, median heuristic)
  * pairwise proxy A-distance (domain classifier)
  * a t-SNE embedding coloured by dataset and by harmonised class

Optionally (--checkpoint) the same is done in the feature space of a model
fine-tuned on a source dataset, to show whether fine-tuning narrows the gap.

Usage: python scripts/analyse_domain_shift.py --backbone convnext_tiny
Writes: results/domain_shift.csv, results/features_<tag>.npz, results/figures/tsne_<tag>.png
"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from plankton.data import load_index, make_loader  # noqa: E402
from plankton.metrics import mmd_rbf, proxy_a_distance  # noqa: E402
from plankton.models import build_model, extract_features  # noqa: E402
from plankton.taxonomy import Taxonomy  # noqa: E402
from plankton.utils import ROOT, load_config, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--checkpoint", help="optional E3 checkpoint, e.g. results/checkpoints/E3_convnext_tiny_whoi.pt")
    ap.add_argument("--per_dataset", type=int, default=1500)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    tax = Taxonomy.load(ROOT / "configs/taxonomy.yaml")
    res = Path(cfg["results_dir"])
    (res / "figures").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        n_out = state["head.1.weight"].shape[0]
        model = build_model(args.backbone, n_out, pretrained=False)
        model.load_state_dict(state)
        tag = Path(args.checkpoint).stem
    else:
        model = build_model(args.backbone, 2, pretrained=True)
        tag = f"imagenet_{args.backbone}"
    model.to(device)

    to_id = {c: i for i, c in enumerate(tax.classes)}
    feats, labels, doms = [], [], []
    for name in cfg["datasets"]:
        try:
            df = load_index(cfg, name)
        except FileNotFoundError:
            continue
        df = df[df.split == "test"]
        df = df.sample(n=min(args.per_dataset, len(df)), random_state=cfg["seed"])
        f, y = extract_features(model, make_loader(df, to_id, cfg, train=False), device)
        feats.append(f.numpy())
        labels.append(y.numpy())
        doms += [name] * len(y)
        print(f"{name}: {len(y)} feature vectors")
    X, Y, D = np.vstack(feats), np.concatenate(labels), np.array(doms)
    np.savez_compressed(res / f"features_{tag}.npz", X=X, y=Y, d=D)

    rows = []
    names = list(dict.fromkeys(D))
    for a, b in itertools.permutations(names, 2):
        xa, xb = X[D == a], X[D == b]
        rows.append({"space": tag, "source": a, "target": b,
                     "mmd2": mmd_rbf(xa, xb), "proxy_a_distance": proxy_a_distance(xa, xb)})
        print(rows[-1])
    out = res / "domain_shift.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)

    # t-SNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    Z = TSNE(n_components=2, init="pca", perplexity=40, random_state=cfg["seed"]).fit_transform(
        PCA(n_components=50, random_state=cfg["seed"]).fit_transform(X))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for name in names:
        m = D == name
        axes[0].scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.6, label=name)
    axes[0].set_title("t-SNE coloured by dataset (domain)")
    axes[0].legend(markerscale=4)
    cmap = plt.get_cmap("tab10")
    for k, c in enumerate(tax.classes):
        m = Y == k
        if m.any():
            axes[1].scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.6, color=cmap(k % 10), label=c)
    axes[1].set_title("t-SNE coloured by harmonised class")
    axes[1].legend(markerscale=4, fontsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(res / "figures" / f"tsne_{tag}.png", dpi=200)
    print(f"Saved t-SNE and {out}")


if __name__ == "__main__":
    main()
