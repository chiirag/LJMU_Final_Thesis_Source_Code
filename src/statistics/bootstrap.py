"""Resampling designs for paired effects (Appendix F.1, Table F.1).

* whole-series bootstrap: resample series with all their origins and leads
* store-cluster bootstrap: resample stores (M5) with every item in the store
* circular moving-block bootstrap over the ordered origin sequence (wraps = stationarity assumption)
* stationary bootstrap (Politis and Romano, 1994) with geometric block lengths
Percentile intervals; the statistic is recomputed in every replicate. With fewer than two
credible blocks the finite sequence and its range are reported instead.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def _percentile(stats_: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.nanpercentile(stats_, 100 * a)), float(np.nanpercentile(stats_, 100 * (1 - a)))


def relative_gain(cases: pd.DataFrame) -> float:
    """Percentage reduction of mean loss A relative to comparator B."""
    b = cases["loss_b"].mean()
    return float(100 * (b - cases["loss_a"].mean()) / b) if b else np.nan


def cluster_bootstrap(cases: pd.DataFrame, cluster: str, stat: Callable[[pd.DataFrame], float], n_boot: int = 2000,
                      seed: int = 0, level: float = 0.95) -> dict:
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in cases.groupby(cluster)}
    keys = np.array(list(groups))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(keys, size=len(keys), replace=True)
        rep = pd.concat([groups[k].assign(_rep_id=f"{k}#{j}") for j, k in enumerate(draw)], ignore_index=True)
        vals[b] = stat(rep)
    lo, hi = _percentile(vals, level)
    return {"estimate": stat(cases), "lower": lo, "upper": hi, "n_clusters": len(keys), "n_boot": n_boot, "design": f"cluster:{cluster}"}


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    idx = np.concatenate([(s + np.arange(block)) % n for s in starts])
    return idx[:n]


def stationary_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(0, n)
    p = 1.0 / mean_block
    for t in range(1, n):
        idx[t] = rng.integers(0, n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def block_bootstrap(sequence: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0, level: float = 0.95,
                    stationary: bool = False) -> dict:
    x = np.asarray(sequence, dtype=float)
    n = len(x)
    if n < 2 * block:
        return {"estimate": float(x.mean()), "lower": float(x.min()), "upper": float(x.max()), "n": n,
                "note": "fewer than two credible blocks: finite sequence range reported", "design": "none"}
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_indices(n, block, rng) if stationary else circular_block_indices(n, block, rng)
        vals[b] = x[idx].mean()
    lo, hi = _percentile(vals, level)
    return {"estimate": float(x.mean()), "lower": lo, "upper": hi, "n": n, "block": block, "n_boot": n_boot,
            "design": "stationary" if stationary else "circular_moving_block"}
