"""
Walk-forward (expanding window) regime labelling.

For each refit date s:
    1. fit the model on rows [0, s)                       <- the only data the model ever sees
    2. label rows [s, s+refit_every) using the FROZEN model, causally
    3. move forward and repeat

A label produced for day t therefore depends only on (a) parameters estimated from data
strictly before the block started and (b) data up to day t. Nothing from the future.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .models import BASELINE_METHODS, MAIN_METHODS, REGISTRY


@dataclass
class Block:
    method: str
    train_end: int            # model trained on rows [0, train_end)
    test_end: int             # labels produced for rows [train_end, test_end)
    train_labels: np.ndarray  # causal labels the frozen model gives to its own training rows
    fit_seconds: float
    backend: str


def walk_forward(X: pd.DataFrame, cfg: Config, k: int, methods=MAIN_METHODS + BASELINE_METHODS,
                 verbose: bool = True):
    """Returns (labels DataFrame with -1 = unavailable, {method: [Block, ...]})."""
    Xv = X.to_numpy()
    n = len(Xv)
    vol_idx = list(X.columns).index(cfg.vol_col)
    labels = pd.DataFrame(-1, index=X.index, columns=list(methods), dtype=int)
    blocks = {m: [] for m in methods}

    for m in methods:
        prev = None
        for s in range(cfg.min_train_days, n, cfg.refit_every):
            e = min(s + cfg.refit_every, n)
            t0 = time.time()
            model = REGISTRY[m](cfg, k, vol_idx, seed=cfg.seed).fit(Xv[:s], warm_from=prev)
            full = model.predict(Xv[:e])          # causal => rows < s get the same labels as predict(Xv[:s])
            labels.iloc[s:e, labels.columns.get_loc(m)] = full[s:e]
            blocks[m].append(Block(m, s, e, full[:s].copy(), time.time() - t0, getattr(model, "backend", "-")))
            prev = model
        if verbose:
            bk = blocks[m][0].backend
            tt = sum(b.fit_seconds for b in blocks[m])
            print(f"  walk-forward {m:7s} backend={bk:8s} refits={len(blocks[m]):3d}  {tt:6.1f}s", flush=True)
    return labels, blocks
