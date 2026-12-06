"""Vectorised, prefix-only target features for direct multi-horizon trees.

For a row ``i`` issued at origin ``s`` (observations ``1..s`` known, 0-based columns ``0..s-1``):

* lag ``l`` (indexed relative to the first future period ``s + 1``) = ``y_{s+1-l}`` = column ``s - l``
* trailing mean/std/zero share over window ``w`` use columns ``s-w .. s-1``
* the same last observed values serve every lead from that origin (no recomputation on
  future rows, Section 3.2)

Section 4.5 checks: with y = 1..80 and issue after 40, the 7-point trailing mean is 37 and is
unchanged by any modification of observations 41..80.
"""
from __future__ import annotations

import numpy as np


class PrefixSums:
    """Cumulative sums enabling O(1) trailing-window statistics with NaN handling."""

    def __init__(self, Y: np.ndarray):
        Y = Y.astype(np.float64)
        obs = ~np.isnan(Y)
        v = np.where(obs, Y, 0.0)
        n = Y.shape[0]
        z = np.zeros((n, 1))
        self.cs = np.hstack([z, np.cumsum(v, axis=1)])
        self.cs2 = np.hstack([z, np.cumsum(v * v, axis=1)])
        self.cc = np.hstack([z, np.cumsum(obs, axis=1)])
        self.cz = np.hstack([z, np.cumsum(obs & (v == 0), axis=1)])
        self.Y = Y

    def window(self, rows: np.ndarray, s: np.ndarray, w: int) -> dict[str, np.ndarray]:
        lo = np.clip(s - w, 0, None)
        cnt = self.cc[rows, s] - self.cc[rows, lo]
        tot = self.cs[rows, s] - self.cs[rows, lo]
        tot2 = self.cs2[rows, s] - self.cs2[rows, lo]
        zer = self.cz[rows, s] - self.cz[rows, lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt > 0, tot / cnt, np.nan)
            var = np.where(cnt > 1, (tot2 - cnt * mean ** 2) / np.maximum(cnt - 1, 1), np.nan)
            zero_share = np.where(cnt > 0, zer / cnt, np.nan)
        return {"mean": mean, "std": np.sqrt(np.clip(var, 0, None)), "zero_share": zero_share, "count": cnt}

    def lag(self, rows: np.ndarray, s: np.ndarray, lag: int) -> np.ndarray:
        col = s - lag
        out = np.full(len(rows), np.nan)
        ok = col >= 0
        out[ok] = self.Y[rows[ok], col[ok]]
        return out

    def first_observed(self) -> np.ndarray:
        obs = self.cc[:, 1:] > 0
        return np.where(obs.any(axis=1), obs.argmax(axis=1), self.Y.shape[1])

    def first_positive(self) -> np.ndarray:
        pos = np.nan_to_num(self.Y) > 0
        return np.where(pos.any(axis=1), pos.argmax(axis=1), self.Y.shape[1])


def target_block(ps: PrefixSums, rows: np.ndarray, s: np.ndarray, lags: list[int], windows: list[int],
                 stats: tuple[str, ...] = ("mean", "std", "zero_share"), scale: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Target-derived features at origins ``s`` for ``rows``; optionally divided by ``scale``."""
    feats: dict[str, np.ndarray] = {}
    div = scale if scale is not None else 1.0
    for l in lags:
        feats[f"lag_{l}"] = ps.lag(rows, s, l) / div
    for w in windows:
        st = ps.window(rows, s, w)
        if "mean" in stats:
            feats[f"roll_mean_{w}"] = st["mean"] / div
        if "std" in stats:
            feats[f"roll_std_{w}"] = st["std"] / div
        if "zero_share" in stats:
            feats[f"zero_share_{w}"] = st["zero_share"]
    first_obs = ps.first_observed()[rows]
    first_pos = ps.first_positive()[rows]
    feats["age"] = (s - first_obs).astype(np.float64)
    feats["periods_since_first_sale"] = np.where(first_pos < s, s - first_pos, -1).astype(np.float64)
    return feats


def prefix_scale(ps: PrefixSums, rows: np.ndarray, s: np.ndarray, window: int | None = None) -> np.ndarray:
    """Mean absolute value of the prefix (optionally the trailing ``window``); 1 where undefined."""
    Yabs = np.abs(np.nan_to_num(ps.Y))
    cs = np.hstack([np.zeros((Yabs.shape[0], 1)), np.cumsum(Yabs, axis=1)])
    lo = np.zeros_like(s) if window is None else np.clip(s - window, 0, None)
    cnt = ps.cc[rows, s] - ps.cc[rows, lo]
    tot = cs[rows, s] - cs[rows, lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = np.where(cnt > 0, tot / cnt, np.nan)
    return np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
