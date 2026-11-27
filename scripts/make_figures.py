"""Turn results/results.csv into summary numbers and report-ready figures.

Usage: python scripts/make_figures.py
Writes: results/summary.json (the numbers used by fill_documents.py)
        results/figures/*.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plankton.metrics import recovery  # noqa: E402
from plankton.utils import load_config  # noqa: E402

NAMES = {"whoi": "WHOI", "zooscan": "ZooScan", "zoolake": "ZooLake", "ndsb": "NDSB"}
TEAL, NAVY, CORAL, GREY = "#1A9E8F", "#0F2A4A", "#F07B4F", "#9AA5B1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


EXPECTED_TOKENS = (
    ["BEST_BACKBONE", "BEST_PAIR", "BEST_PAIR_GAP", "WORST_PAIR", "WORST_PAIR_GAP", "SPEARMAN_PAD", "SPEARMAN_P",
     "FS_0_F1", "PACE_N_GRANULES", "PACE_CHL_MEDIAN", "PACE_CHL_P10", "PACE_CHL_P90"]
    + [f"{a}_{e}" for e in ("E1", "E2", "E3") for a in ("IN", "CROSS", "GAP", "REL")]
    + [f"BB_{b}_{m}" for b in ("RESNET50", "EFFICIENTNET_B0", "CONVNEXT_TINY") for m in ("IN", "CROSS", "GAP")]
    + [f"FS_{k}_{m}" for k in (5, 10, 20) for m in ("F1", "REC")]
    + [f"{p}_{a}_{b}" for p in ("M", "PAD") for a in ("WHOI", "ZOOSCAN", "ZOOLAKE", "NDSB")
       for b in ("WHOI", "ZOOSCAN", "ZOOLAKE", "NDSB")]
    + [f"{p}_{d}" for p in ("N", "K") for d in ("WHOI", "ZOOSCAN", "ZOOLAKE", "NDSB")]
    + ["INTERP_MATRIX", "INTERP_METHODS", "INTERP_BACKBONES", "INTERP_FEWSHOT", "INTERP_DOMAIN",
       "INTERP_WORST", "INTERP_PACE", "ABSTRACT_FINDING", "CONCL_TAKEAWAY"])


def _f(S, k):
    try:
        return float(str(S.get(k, "")).rstrip("%"))
    except ValueError:
        return float("nan")


def interpretations(S, mat, datasets, c3, cross, curve, fracs):
    """Plain-language sentences written from the actual numbers (no claims beyond them)."""
    T = {}
    names = [NAMES[d] for d in datasets]
    # matrix
    diag = np.array([mat[i, i] for i in range(len(datasets))])
    off = mat[~np.eye(len(datasets), dtype=bool)]
    off = off[~np.isnan(off)]
    if len(off) and not np.all(np.isnan(diag)):
        n_rows_ok = sum(1 for i in range(len(datasets))
                        if not np.isnan(mat[i, i]) and np.all(np.nan_to_num(np.delete(mat[i], i), nan=-1) < mat[i, i]))
        n_skip = int(np.isnan(mat).sum())
        T["INTERP_MATRIX"] = (
            f"Averaged over the matrix, in-domain cells scored {np.nanmean(diag):.3f} and cross-dataset cells "
            f"{np.mean(off):.3f}. In {n_rows_ok} of {len(datasets)} rows the in-domain score was higher than every "
            f"cross-dataset score in the same row, so a model's accuracy on its own test set was "
            f"{'a consistent' if n_rows_ok == len(datasets) else 'not always a'} upper bound for its accuracy elsewhere. "
            f"Cross-dataset macro-F1 ranged from {np.min(off):.3f} to {np.max(off):.3f}"
            + (f", and {n_skip} pair(s) shared fewer than two classes and were not evaluated." if n_skip else "."))
    # methods
    e = {k: (_f(S, f"IN_{k}"), _f(S, f"CROSS_{k}"), _f(S, f"GAP_{k}")) for k in ("E1", "E2", "E3")}
    label = {"E1": "the small CNN trained from scratch", "E2": "the linear probe", "E3": "full fine-tuning"}
    valid = {k: v for k, v in e.items() if not np.isnan(v[1])}
    if valid:
        best = max(valid, key=lambda k: valid[k][1])
        small = min(valid, key=lambda k: valid[k][2])
        txt = (f"The highest mean cross-dataset macro-F1 came from {label[best]} ({valid[best][1]:.3f}), and the "
               f"smallest mean gap from {label[small]} (ΔF1 = {valid[small][2]:.3f}).")
        if "E1" in valid and "E3" in valid:
            d_in, d_cross = valid["E3"][0] - valid["E1"][0], valid["E3"][1] - valid["E1"][1]
            txt += (f" Compared with training from scratch, fine-tuning an ImageNet backbone changed in-domain "
                    f"macro-F1 by {d_in:+.3f} and cross-dataset macro-F1 by {d_cross:+.3f}; the gap itself "
                    f"{'narrowed' if valid['E3'][2] < valid['E1'][2] else 'did not narrow'} "
                    f"({valid['E1'][2]:.3f} → {valid['E3'][2]:.3f}).")
        if "E2" in valid and "E3" in valid:
            txt += (f" Frozen ImageNet features (linear probe) reached {valid['E2'][1]:.3f} across datasets versus "
                    f"{valid['E3'][1]:.3f} with fine-tuning.")
        T["INTERP_METHODS"] = txt
        T["ABSTRACT_FINDING"] = (
            f"Across datasets, {label[best]} transferred best, while the gap between in-domain and cross-dataset "
            f"performance remained {'large' if _f(S, 'GAP_E3') > 0.15 else 'moderate' if _f(S, 'GAP_E3') > 0.05 else 'small'} "
            f"for every strategy, showing that ImageNet pretraining alone does not remove instrument-specific "
            f"domain shift." if _f(S, "GAP_E3") > 0.05 else
            f"Across datasets, {label[best]} transferred best, and the gap between in-domain and cross-dataset "
            f"performance was small.")
    # backbones
    bbs = {b: (_f(S, f"BB_{b}_IN"), _f(S, f"BB_{b}_CROSS"), _f(S, f"BB_{b}_GAP"))
           for b in ("RESNET50", "EFFICIENTNET_B0", "CONVNEXT_TINY")}
    bbs = {b: v for b, v in bbs.items() if not np.isnan(v[0])}
    pretty = {"RESNET50": "ResNet-50", "EFFICIENTNET_B0": "EfficientNet-B0", "CONVNEXT_TINY": "ConvNeXt-Tiny"}
    if len(bbs) >= 2:
        bi = max(bbs, key=lambda b: bbs[b][0]); bc = max(bbs, key=lambda b: bbs[b][1] if not np.isnan(bbs[b][1]) else -1)
        spread = max(v[1] for v in bbs.values()) - min(v[1] for v in bbs.values())
        T["INTERP_BACKBONES"] = (
            f"{pretty[bi]} had the best in-domain score ({bbs[bi][0]:.3f}) and {pretty[bc]} the best cross-dataset "
            f"score ({bbs[bc][1]:.3f}){', so the same backbone led on both' if bi == bc else ', so in-domain ranking did not fully predict transfer'}. "
            f"Cross-dataset scores of the backbones differed by at most {spread:.3f}"
            + (", which is small relative to the domain gap itself." if spread < _f(S, "GAP_E3") else ".")
            + (" EfficientNet-B0 achieved this with about a fifth of the parameters of the other two."
               if "EFFICIENTNET_B0" in bbs else ""))
    # few-shot
    if curve and fracs:
        rec = {int(round(f * 100)): _f(S, f"FS_{int(round(f * 100))}_REC") for f in fracs}
        half = [k for k, v in sorted(rec.items()) if not np.isnan(v) and v >= 50]
        T["INTERP_FEWSHOT"] = (
            f"Cross-dataset macro-F1 rose from {curve[0]:.3f} without target labels to {curve[-1]:.3f} with "
            f"{int(round(fracs[-1] * 100))}% of them. "
            + (f"Half of the domain gap was recovered with {half[0]}% of the target labels." if half else
               "Even the largest fraction tested recovered less than half of the gap, so more target labelling or "
               "unsupervised adaptation would be needed."))
    # domain distance
    rho = _f(S, "SPEARMAN_PAD")
    if not np.isnan(rho):
        strength = "strong" if abs(rho) >= 0.7 else "moderate" if abs(rho) >= 0.4 else "weak"
        T["INTERP_DOMAIN"] = (
            f"The rank correlation between proxy A-distance and ΔF1 was {strength} and "
            f"{'positive' if rho > 0 else 'negative'} (ρ = {rho:.2f}, p = {S.get('SPEARMAN_P', '–')}): "
            + ("dataset pairs that are easier to tell apart in feature space also lost more accuracy."
               if rho >= 0.4 else "feature-space distance alone was not a reliable predictor of the accuracy drop.")
            + " High A-distances (close to 2) mean the instruments are almost perfectly separable from appearance alone.")
    # worst pair
    if c3 is not None and len(c3):
        hi = c3.iloc[-1]
        rec = json.loads(hi.per_class_recall)
        if rec:
            lo_c = sorted(rec, key=rec.get)[:2]
            hi_c = max(rec, key=rec.get)
            T["INTERP_WORST"] = (
                f"For {NAMES[hi.source]} → {NAMES[hi.target]}, recall was lowest for "
                + " and ".join(f"{c} ({rec[c]:.2f})" for c in lo_c)
                + f" and highest for {hi_c} ({rec[hi_c]:.2f}), so the accuracy loss is concentrated in a few groups "
                  f"rather than spread evenly.")
    # PACE
    if S.get("PACE_CHL_MEDIAN"):
        T["INTERP_PACE"] = (
            f"Across {S['PACE_N_GRANULES']} OCI granules with valid pixels over the study region, median "
            f"chlorophyll-a was {S['PACE_CHL_MEDIAN']} mg m⁻³ (10th–90th percentile range {S['PACE_CHL_P10']}–"
            f"{S['PACE_CHL_P90']} mg m⁻³). The satellite dates are not matched to the image collection dates, so this "
            f"describes typical conditions in the region rather than the conditions of individual samples.")
    else:
        T["INTERP_PACE"] = "No PACE granules were processed in this run."
    if not np.isnan(_f(S, "GAP_E3")):
        T["CONCL_TAKEAWAY"] = (
            f"In short, a plankton classifier should not be expected to keep its in-domain accuracy on a new "
            f"instrument: the mean loss was {S['GAP_E3']} macro-F1 ({S['REL_E3']})"
            + (f", and labelling {10}% of the new data recovered {S.get('FS_10_REC', '–')} of it." if S.get("FS_10_REC") else "."))
    return T


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    res = Path(cfg["results_dir"])
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(res / "results.csv")
    df["in_domain"] = df.source == df.target
    datasets = [d for d in cfg["datasets"] if d in set(df.source) | set(df.target)]
    S = {}

    base = df[df.exp.isin(["E1", "E2", "E3"]) & (df.frac == 0)]
    cross = base[~base.in_domain].copy()
    cross["delta_f1"] = cross.src_shared_f1 - cross.macro_f1
    cross["rel_drop"] = cross.delta_f1 / cross.src_shared_f1

    # --- headline backbone = best mean in-domain F1 under E3 ---
    e3 = base[base.exp == "E3"]
    bb_rank = e3[e3.in_domain].groupby("backbone").macro_f1.mean().sort_values(ascending=False)
    best_bb = bb_rank.index[0]
    S["BEST_BACKBONE"] = best_bb

    # --- train/test matrix for the headline model ---
    head = e3[e3.backbone == best_bb]
    mat = np.full((len(datasets), len(datasets)), np.nan)
    for i, s in enumerate(datasets):
        for j, t in enumerate(datasets):
            r = head[(head.source == s) & (head.target == t)]
            if len(r):
                mat[i, j] = r.macro_f1.iloc[0]
            S[f"M_{s.upper()}_{t.upper()}"] = f3(mat[i, j]) if not np.isnan(mat[i, j]) else "–"
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(datasets)), [NAMES[d] for d in datasets])
    ax.set_yticks(range(len(datasets)), [NAMES[d] for d in datasets])
    ax.set_xlabel("Test dataset (target)")
    ax.set_ylabel("Training dataset (source)")
    for i in range(len(datasets)):
        for j in range(len(datasets)):
            txt = "–" if np.isnan(mat[i, j]) else f"{mat[i, j]:.2f}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if mat[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Macro-F1")
    ax.set_title(f"Cross-dataset macro-F1 (E3, {best_bb})")
    fig.tight_layout()
    fig.savefig(figs / "fig_matrix.png", dpi=220)
    plt.close(fig)

    # --- method comparison E1-E3 ---
    rows = []
    for exp in ["E1", "E2", "E3"]:
        sub_bb = "smallcnn" if exp == "E1" else best_bb
        b = base[(base.exp == exp) & (base.backbone == sub_bb)]
        c = cross[(cross.exp == exp) & (cross.backbone == sub_bb)]
        vals = {"in": b[b.in_domain].macro_f1.mean(), "cross": c.macro_f1.mean(),
                "gap": c.delta_f1.mean(), "rel": c.rel_drop.mean()}
        S[f"IN_{exp}"], S[f"CROSS_{exp}"] = f3(vals["in"]), f3(vals["cross"])
        S[f"GAP_{exp}"], S[f"REL_{exp}"] = f3(vals["gap"]), pct(vals["rel"])
        rows.append((exp, vals))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(rows))
    labels = ["E1 scratch CNN", "E2 linear probe", "E3 fine-tune"]
    ax.bar(x - 0.18, [r[1]["in"] for r in rows], 0.36, color=NAVY, label="In-domain")
    ax.bar(x + 0.18, [r[1]["cross"] for r in rows], 0.36, color=TEAL, label="Cross-dataset (mean)")
    for i, r in enumerate(rows):
        for dx, v in ((-0.18, r[1]["in"]), (0.18, r[1]["cross"])):
            if not np.isnan(v):
                ax.text(i + dx, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False)
    ax.set_title("In-domain vs cross-dataset performance by method")
    fig.tight_layout()
    fig.savefig(figs / "fig_methods.png", dpi=220)
    plt.close(fig)

    # --- backbone comparison under E3 ---
    bbs = sorted(e3.backbone.unique(), key=lambda b: -bb_rank.get(b, 0))
    for b in bbs:
        c = cross[(cross.exp == "E3") & (cross.backbone == b)]
        S[f"BB_{b.upper()}_IN"] = f3(e3[(e3.backbone == b) & e3.in_domain].macro_f1.mean())
        S[f"BB_{b.upper()}_CROSS"] = f3(c.macro_f1.mean())
        S[f"BB_{b.upper()}_GAP"] = f3(c.delta_f1.mean())
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(bbs))
    ax.bar(x - 0.18, [e3[(e3.backbone == b) & e3.in_domain].macro_f1.mean() for b in bbs], 0.36, color=NAVY,
           label="In-domain")
    ax.bar(x + 0.18, [cross[(cross.exp == "E3") & (cross.backbone == b)].macro_f1.mean() for b in bbs], 0.36,
           color=TEAL, label="Cross-dataset (mean)")
    ax.set_xticks(x, bbs)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False)
    ax.set_title("Backbone comparison (E3 full fine-tuning)")
    fig.tight_layout()
    fig.savefig(figs / "fig_backbones.png", dpi=220)
    plt.close(fig)

    # --- best / worst transfer pairs ---
    c3 = cross[(cross.exp == "E3") & (cross.backbone == best_bb)].sort_values("delta_f1")
    curve, fracs = None, []
    if len(c3):
        lo, hi = c3.iloc[0], c3.iloc[-1]
        S["BEST_PAIR"] = f"{NAMES[lo.source]} → {NAMES[lo.target]}"
        S["BEST_PAIR_GAP"] = f3(lo.delta_f1)
        S["WORST_PAIR"] = f"{NAMES[hi.source]} → {NAMES[hi.target]}"
        S["WORST_PAIR_GAP"] = f3(hi.delta_f1)
        # per-class recall of the worst pair
        rec = json.loads(hi.per_class_recall)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(list(rec.keys()), list(rec.values()), color=CORAL)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall on target")
        ax.set_title(f"Per-class recall, hardest transfer: {S['WORST_PAIR']}")
        fig.tight_layout()
        fig.savefig(figs / "fig_worst_pair_recall.png", dpi=220)
        plt.close(fig)

    # --- few-shot adaptation (E4) ---
    e4 = df[(df.exp == "E4") & (df.backbone == best_bb)]
    fracs = sorted(e4.frac.unique())
    S["FS_0_F1"] = S.get("CROSS_E3", "n/a")
    curve = [cross[(cross.exp == "E3") & (cross.backbone == best_bb)].macro_f1.mean()]
    for fr in fracs:
        sub = e4[e4.frac == fr].merge(c3[["source", "target", "macro_f1", "src_shared_f1"]],
                                      on=["source", "target"], suffixes=("", "_zero"))
        mean_f1 = sub.macro_f1.mean()
        rec = np.nanmean([recovery(z, a, i) for z, a, i in
                          zip(sub.macro_f1_zero, sub.macro_f1, sub.src_shared_f1_zero)]) if len(sub) else np.nan
        key = int(round(fr * 100))
        S[f"FS_{key}_F1"], S[f"FS_{key}_REC"] = f3(mean_f1), pct(rec)
        curve.append(mean_f1)
    if fracs:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        xs = [0] + [100 * f for f in fracs]
        ax.plot(xs, curve, "-o", color=TEAL, lw=2)
        ax.axhline(base[(base.exp == "E3") & (base.backbone == best_bb) & base.in_domain].macro_f1.mean(),
                   color=NAVY, ls="--", label="mean in-domain")
        ax.set_xlabel("% of target training labels used")
        ax.set_ylabel("Macro-F1 on target")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False)
        ax.set_title("Few-shot adaptation recovers cross-dataset accuracy")
        fig.tight_layout()
        fig.savefig(figs / "fig_fewshot.png", dpi=220)
        plt.close(fig)

    # --- domain distance vs accuracy drop ---
    ds_path = res / "domain_shift.csv"
    if ds_path.exists():
        ds = pd.read_csv(ds_path)
        ds = ds[ds.space.str.startswith("imagenet")]
        m = c3.merge(ds, on=["source", "target"])
        if len(m) >= 3:
            from scipy.stats import spearmanr
            rho, p = spearmanr(m.proxy_a_distance, m.delta_f1)
            S["SPEARMAN_PAD"], S["SPEARMAN_P"] = f"{rho:.2f}", f"{p:.3f}"
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            ax.scatter(m.proxy_a_distance, m.delta_f1, color=CORAL, s=40)
            for _, r in m.iterrows():
                ax.annotate(f"{NAMES[r.source]}→{NAMES[r.target]}", (r.proxy_a_distance, r.delta_f1),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.set_xlabel("Proxy A-distance (ImageNet features)")
            ax.set_ylabel("ΔF1 (in-domain − cross)")
            ax.set_title(f"Feature-space distance vs accuracy drop (ρ = {rho:.2f})")
            fig.tight_layout()
            fig.savefig(figs / "fig_gap_vs_distance.png", dpi=220)
            plt.close(fig)
        for _, r in ds.iterrows():
            S[f"PAD_{r.source.upper()}_{r.target.upper()}"] = f"{r.proxy_a_distance:.2f}"

    # --- dataset sizes for the report ---
    summ = Path(cfg["index_dir"]) / "summary.csv"
    if summ.exists():
        sm = pd.read_csv(summ)
        for d, g in sm.groupby("dataset"):
            tot = g[[c for c in ("train", "val", "test") if c in g]].sum().sum()
            S[f"N_{d.upper()}"] = f"{int(tot):,}"
            S[f"K_{d.upper()}"] = str(len(g))

    # --- PACE context ---
    pace_csv = res / "pace_chl_summary.csv"
    if pace_csv.exists():
        pc = pd.read_csv(pace_csv)
        pc = pc[pc.get("n_pixels", 0) > 0] if "n_pixels" in pc else pc
        if len(pc):
            S["PACE_N_GRANULES"] = str(len(pc))
            S["PACE_CHL_MEDIAN"] = f"{pc['median'].median():.2f}"
            S["PACE_CHL_P10"] = f"{pc['p10'].min():.2f}"
            S["PACE_CHL_P90"] = f"{pc['p90'].max():.2f}"

    S.update(interpretations(S, mat, datasets, c3, cross, curve if fracs else None, fracs))

    # every token the documents use gets a value, so nothing is left as {{...}}
    for k in EXPECTED_TOKENS:
        S.setdefault(k, "–")

    (res / "summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False))
    print(json.dumps(S, indent=2, ensure_ascii=False))
    print(f"Figures in {figs}")


if __name__ == "__main__":
    main()
