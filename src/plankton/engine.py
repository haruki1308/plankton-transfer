"""Training and prediction loops."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .models import param_groups, set_backbone_trainable


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_logits(model, loader, device=None) -> tuple[np.ndarray, np.ndarray]:
    device = device or _device()
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def predict_restricted(logits: np.ndarray, allowed: list[int]) -> np.ndarray:
    """Arg-max over a subset of classes (used for cross-dataset tests on shared classes)."""
    sub = logits[:, allowed]
    return np.asarray(allowed)[sub.argmax(1)]


def _run_epochs(model, train_loader, val_loader, criterion, optimizer, epochs, cfg, device,
                frozen: bool, log, tag: str):
    amp = cfg["train"].get("amp", True) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    steps = max(1, epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    best_f1, best_state, bad = -1.0, None, 0
    patience = cfg["train"]["patience"]
    labels = list(range(model.head[-1].out_features))
    for ep in range(epochs):
        model.train()
        if frozen:
            set_backbone_trainable(model, False)  # keep BN in eval mode
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        logits, yv = predict_logits(model, val_loader, device)
        f1 = f1_score(yv, logits.argmax(1), labels=labels, average="macro", zero_division=0)
        log(f"[{tag}] epoch {ep + 1}/{epochs} loss {tot / max(n, 1):.4f} val macro-F1 {f1:.4f} "
            f"({time.time() - t0:.0f}s)")
        if f1 > best_f1 + 1e-4:
            best_f1, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                log(f"[{tag}] early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_f1


def fit(model, train_loader, val_loader, cfg, mode: str, weights=None, log=print,
        epochs_override: dict | None = None):
    """Train a model.

    mode = 'scratch'  : all weights trained from random init (E1)
           'linear'   : backbone frozen, only the head is trained (E2)
           'finetune' : stage 1 head only, stage 2 full network (E3, and E4 adaptation)
    """
    device = _device()
    model.to(device)
    tc = cfg["train"]
    ep = {"frozen": tc["epochs_frozen"], "finetune": tc["epochs_finetune"], "scratch": tc["epochs_scratch"]}
    ep.update(epochs_override or {})
    criterion = nn.CrossEntropyLoss(
        weight=weights.to(device) if (weights is not None and tc.get("class_weighted_loss")) else None,
        label_smoothing=tc.get("label_smoothing", 0.0))

    if mode == "scratch":
        set_backbone_trainable(model, True)
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr_head"], weight_decay=tc["weight_decay"])
        return _run_epochs(model, train_loader, val_loader, criterion, opt, ep["scratch"], cfg, device,
                           False, log, "scratch")

    # Stage 1: frozen backbone, train head
    set_backbone_trainable(model, False)
    opt = torch.optim.AdamW(model.head.parameters(), lr=tc["lr_head"], weight_decay=tc["weight_decay"])
    n1 = ep["frozen"] if mode == "finetune" else ep["frozen"] + ep["finetune"]
    best = _run_epochs(model, train_loader, val_loader, criterion, opt, n1, cfg, device, True, log,
                       "head")
    if mode == "linear":
        return best

    # Stage 2: unfreeze and fine-tune with discriminative learning rates
    set_backbone_trainable(model, True)
    opt = torch.optim.AdamW(param_groups(model, tc["lr_head"] / 10, tc["lr_backbone"], tc["weight_decay"]))
    return _run_epochs(model, train_loader, val_loader, criterion, opt, ep["finetune"], cfg, device,
                       False, log, "finetune")
