"""Run the full source x target experiment matrix (E1-E4).

Usage examples:
    python scripts/run_experiments.py                         # everything in the config
    python scripts/run_experiments.py --exp E3 --backbones convnext_tiny --sources whoi
    python scripts/run_experiments.py --quick                 # 2 epochs, 200 imgs/class: smoke test

Results are appended row by row to results/results.csv, so a disconnected Colab
session can simply be restarted: finished rows are skipped.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from plankton.data import class_weights, load_index, make_loader  # noqa: E402
from plankton.engine import fit, predict_logits, predict_restricted  # noqa: E402
from plankton.metrics import classification_report  # noqa: E402
from plankton.models import build_model  # noqa: E402
from plankton.taxonomy import Taxonomy, shared_classes  # noqa: E402
from plankton.utils import ROOT, get_logger, load_config, seed_everything  # noqa: E402

MODE = {"E1": "scratch", "E2": "linear", "E3": "finetune"}
COLUMNS = ["exp", "backbone", "frac", "source", "target", "n_shared", "shared", "n_test", "accuracy",
           "macro_f1", "balanced_acc", "src_shared_f1", "macro_f1_all_target_classes", "n_fewshot_train",
           "per_class_recall", "confusion"]


def classes_of(df, tax):
    present = set(df["label"])
    return [c for c in tax.classes if c in present]


def done_keys(csv):
    if not csv.exists():
        return set()
    d = pd.read_csv(csv)
    return set(zip(d.exp, d.backbone, d.source, d.target, d.frac.round(3)))


def append_row(csv, row):
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(csv, mode="a", header=not csv.exists(), index=False)


def evaluate(model, src, tgt, cls_s, cls_t, idx, cfg, extra):
    """Evaluate a model whose head covers cls_s on target test, restricted to shared classes."""
    shared = shared_classes(cls_s, cls_t)
    if len(shared) < cfg["experiments"]["min_shared_classes"]:
        return None
    to_id = {c: i for i, c in enumerate(cls_s)}
    allowed = [to_id[c] for c in shared]

    def score(df):
        df = df[(df.split == "test") & (df.label.isin(shared))]
        logits, y = predict_logits(model, make_loader(df, to_id, cfg, train=False))
        return classification_report(y, predict_restricted(logits, allowed), labels=allowed)

    tgt_rep = score(idx[tgt])
    src_rep = score(idx[src]) if tgt != src else tgt_rep
    return {
        **extra, "source": src, "target": tgt, "n_shared": len(shared), "shared": "|".join(shared),
        "n_test": tgt_rep["n"], "accuracy": tgt_rep["accuracy"], "macro_f1": tgt_rep["macro_f1"],
        "balanced_acc": tgt_rep["balanced_acc"], "src_shared_f1": src_rep["macro_f1"],
        "per_class_recall": json.dumps(dict(zip(shared, np.round(tgt_rep["per_class_recall"], 4).tolist()))),
        "confusion": json.dumps(tgt_rep["confusion"]),
    }


def fewshot_split(df, frac, seed):
    """Stratified sample of `frac` of the target training set (at least 2 per class)."""
    tr = df[df.split == "train"]
    parts = [g.sample(n=max(2, int(round(frac * len(g)))), random_state=seed) for _, g in tr.groupby("label")]
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--exp", nargs="*")
    ap.add_argument("--backbones", nargs="*")
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.quick:
        cfg["train"].update(epochs_frozen=1, epochs_finetune=1, epochs_scratch=2)
        cfg["experiments"]["fewshot_epochs"] = 1
    seed_everything(cfg["seed"])
    tax = Taxonomy.load(ROOT / "configs/taxonomy.yaml")
    res = Path(cfg["results_dir"])
    (res / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = get_logger("exp", res / "train.log").info
    csv = res / "results.csv"
    done = done_keys(csv)

    idx = {}
    for name in cfg["datasets"]:
        try:
            df = load_index(cfg, name)
        except FileNotFoundError:
            continue
        if args.quick:
            df = pd.concat([df[df.split == "train"].groupby("label").head(200),
                            df[df.split != "train"].groupby(["label", "split"]).head(60)])
        idx[name] = df
    if not idx:
        sys.exit("No indexes found. Run scripts/prepare_data.py first.")
    cls = {n: classes_of(d, tax) for n, d in idx.items()}
    log(f"Datasets: { {n: len(c) for n, c in cls.items()} }")

    exps = args.exp or cfg["experiments"]["run"]
    sources = args.sources or list(idx)
    backbones = args.backbones or cfg["experiments"]["backbones"]

    for src in sources:
        cls_s = cls[src]
        to_id = {c: i for i, c in enumerate(cls_s)}
        d = idx[src]
        tr_loader = make_loader(d[d.split == "train"], to_id, cfg, train=True)
        va_loader = make_loader(d[d.split == "val"], to_id, cfg, train=False)
        w = class_weights(d[d.split == "train"], cls_s)

        run_list = [e for e in exps if e in MODE]
        if "E4" in exps and "E3" not in run_list:
            run_list.append("E3")  # E4 starts from the E3 checkpoint
        for exp in run_list:
            for bb in (["smallcnn"] if exp == "E1" else backbones):
                pending = [t for t in idx if (exp, bb, src, t, 0.0) not in done]
                ckpt = res / "checkpoints" / f"{exp}_{bb}_{src}.pt"
                need_e4 = exp == "E3" and "E4" in exps
                if not pending and not need_e4:
                    continue
                seed_everything(cfg["seed"])
                model = build_model(bb, len(cls_s), pretrained=exp != "E1")
                if ckpt.exists():
                    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
                    model.to("cuda" if torch.cuda.is_available() else "cpu")
                    log(f"Loaded {ckpt.name}")
                else:
                    log(f"=== {exp} {bb} trained on {src} ({len(cls_s)} classes) ===")
                    fit(model, tr_loader, va_loader, cfg, MODE[exp], weights=w, log=log)
                    torch.save(model.state_dict(), ckpt)
                for tgt in pending:
                    row = evaluate(model, src, tgt, cls_s, cls[tgt], idx, cfg,
                                   {"exp": exp, "backbone": bb, "frac": 0.0})
                    if row:
                        append_row(csv, row)
                        log(f"{exp} {bb} {src}->{tgt}: macro-F1 {row['macro_f1']:.3f} "
                            f"(in-domain on shared {row['src_shared_f1']:.3f}, {row['n_shared']} classes)")

                if need_e4:
                    run_fewshot(model, bb, src, cls, idx, cfg, csv, done, log)


def run_fewshot(base_model, bb, src, cls, idx, cfg, csv, done, log):
    """E4: adapt the source-trained E3 model with a small labelled fraction of each target."""
    cls_s = cls[src]
    for tgt in idx:
        if tgt == src:
            continue
        cls_t = cls[tgt]
        if len(shared_classes(cls_s, cls_t)) < cfg["experiments"]["min_shared_classes"]:
            continue
        for frac in cfg["experiments"]["fewshot_fractions"]:
            if ("E4", bb, src, tgt, round(frac, 3)) in done:
                continue
            model = copy.deepcopy(base_model).cpu()
            # New head over the target classes, initialised from the source head where classes match
            old = model.head[-1]
            new = torch.nn.Linear(old.in_features, len(cls_t))
            with torch.no_grad():
                for j, c in enumerate(cls_t):
                    if c in cls_s:
                        i = cls_s.index(c)
                        new.weight[j] = old.weight[i]
                        new.bias[j] = old.bias[i]
            model.head[-1] = new
            to_id = {c: i for i, c in enumerate(cls_t)}
            d = idx[tgt]
            few = fewshot_split(d, frac, cfg["seed"])
            ep = cfg["experiments"]["fewshot_epochs"]
            fit(model, make_loader(few, to_id, cfg, train=True), make_loader(d[d.split == "val"], to_id, cfg, False),
                cfg, "finetune", weights=class_weights(few, cls_t), log=log,
                epochs_override={"frozen": 1, "finetune": ep})
            # evaluate on the same shared classes as the zero-shot cross-dataset row
            row = evaluate_adapted(model, src, tgt, cls_s, cls_t, idx, cfg, bb, frac, len(few))
            append_row(csv, row)
            log(f"E4 {bb} {src}->{tgt} @{int(frac * 100)}%: macro-F1 {row['macro_f1']:.3f}")


def evaluate_adapted(model, src, tgt, cls_s, cls_t, idx, cfg, bb, frac, n_few):
    shared = shared_classes(cls_s, cls_t)
    to_id = {c: i for i, c in enumerate(cls_t)}
    allowed = [to_id[c] for c in shared]
    df = idx[tgt]
    df_s = df[(df.split == "test") & (df.label.isin(shared))]
    logits, y = predict_logits(model, make_loader(df_s, to_id, cfg, train=False))
    rep = classification_report(y, predict_restricted(logits, allowed), labels=allowed)
    df_all = df[df.split == "test"]
    logits_a, y_a = predict_logits(model, make_loader(df_all, to_id, cfg, train=False))
    rep_all = classification_report(y_a, logits_a.argmax(1), labels=list(range(len(cls_t))))
    return {"exp": "E4", "backbone": bb, "frac": round(frac, 3), "source": src, "target": tgt,
            "n_shared": len(shared), "shared": "|".join(shared), "n_test": rep["n"],
            "accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "balanced_acc": rep["balanced_acc"],
            "src_shared_f1": np.nan, "macro_f1_all_target_classes": rep_all["macro_f1"],
            "n_fewshot_train": n_few,
            "per_class_recall": json.dumps(dict(zip(shared, np.round(rep["per_class_recall"], 4).tolist()))),
            "confusion": json.dumps(rep["confusion"])}


if __name__ == "__main__":
    main()
