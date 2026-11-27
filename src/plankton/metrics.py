"""Classification and domain-shift metrics (NumPy / scikit-learn only)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import cross_val_score


def classification_report(y_true, y_pred, labels) -> dict:
    """Accuracy, macro-F1, balanced accuracy and per-class recall for the given label ids."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "per_class_recall": recall_score(y_true, y_pred, labels=labels, average=None,
                                         zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def domain_gap(in_domain_f1: float, cross_f1: float) -> dict:
    """Absolute and relative drop in macro-F1 when moving to a new dataset."""
    delta = in_domain_f1 - cross_f1
    rel = delta / in_domain_f1 if in_domain_f1 > 0 else float("nan")
    return {"delta_f1": float(delta), "relative_drop": float(rel)}


def recovery(cross_f1: float, adapted_f1: float, in_domain_f1: float) -> float:
    """Share of the domain gap closed by adaptation (0 = none, 1 = fully closed)."""
    gap = in_domain_f1 - cross_f1
    return float((adapted_f1 - cross_f1) / gap) if gap > 1e-9 else float("nan")


def _rbf_kernel(a, b, gamma):
    sq = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(sq, 0))


def mmd_rbf(x: np.ndarray, y: np.ndarray, gamma: float | None = None, max_n: int = 2000,
            seed: int = 0) -> float:
    """Unbiased squared Maximum Mean Discrepancy between two feature sets (RBF kernel).

    gamma defaults to 1 / median pairwise squared distance (median heuristic).
    """
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        x = x[rng.choice(len(x), max_n, replace=False)]
    if len(y) > max_n:
        y = y[rng.choice(len(y), max_n, replace=False)]
    x, y = x.astype(np.float64), y.astype(np.float64)
    if gamma is None:
        z = np.vstack([x, y])
        idx = rng.choice(len(z), min(len(z), 500), replace=False)
        zs = z[idx]
        d = (zs ** 2).sum(1)[:, None] + (zs ** 2).sum(1)[None, :] - 2 * zs @ zs.T
        med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
        gamma = 1.0 / med
    kxx, kyy, kxy = _rbf_kernel(x, x, gamma), _rbf_kernel(y, y, gamma), _rbf_kernel(x, y, gamma)
    m, n = len(x), len(y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())


def proxy_a_distance(x: np.ndarray, y: np.ndarray, max_n: int = 2000, seed: int = 0) -> float:
    """Proxy A-distance (Ben-David et al.): 2 * (1 - 2 * err) of a domain classifier.

    0 means the two feature sets are indistinguishable; 2 means perfectly separable.
    """
    rng = np.random.default_rng(seed)
    n = min(len(x), len(y), max_n)
    x = x[rng.choice(len(x), n, replace=False)]
    y = y[rng.choice(len(y), n, replace=False)]
    feats = np.vstack([x, y])
    dom = np.r_[np.zeros(n), np.ones(n)]
    clf = LogisticRegression(max_iter=2000, C=1.0)
    acc = cross_val_score(clf, feats, dom, cv=5, scoring="accuracy").mean()
    err = 1.0 - acc
    return float(2.0 * (1.0 - 2.0 * min(err, 0.5)))
