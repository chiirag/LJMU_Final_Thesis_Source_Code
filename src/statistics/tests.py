"""Forecast-comparison tests and multiplicity control (Appendix F.2).

Diebold-Mariano on an ordered sequence of issue-level loss differences with a Newey-West
(Bartlett) long-run variance; the bandwidth is expressed in *issue intervals* and derived
from horizon overlap: lag = ceil(H / spacing) - 1, never more than J // 3 by default.
The Harvey-Leybourne-Newbold correction
    sqrt([J + 1 - 2h + h(h - 1)/J] / J)
is applied only when explicitly flagged as justified (regular one-step-spaced origins with a
single horizon). Holm adjusts the complete pre-declared family of p-values.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def newey_west_variance(d: np.ndarray, lag: int) -> float:
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    gamma0 = np.dot(d, d) / n
    lrv = gamma0
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * np.dot(d[k:], d[:-k]) / n
    return float(max(lrv, 0.0))


def overlap_bandwidth(horizon: int, spacing: int, n_origins: int, cap_fraction: float = 1 / 3) -> int:
    lag = max(0, math.ceil(horizon / max(spacing, 1)) - 1)
    return int(min(lag, max(0, int(n_origins * cap_fraction))))


def diebold_mariano(d: np.ndarray, lag: int, hln: bool = False, h: int | None = None) -> dict:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    J = len(d)
    if J < 3:
        return {"statistic": np.nan, "p_value": np.nan, "J": J, "lag": lag, "note": "too few origins"}
    var = newey_west_variance(d, lag)
    if var <= 0:
        return {"statistic": np.nan, "p_value": np.nan, "J": J, "lag": lag, "note": "non-positive long-run variance"}
    stat = d.mean() / math.sqrt(var / J)
    df = None
    if hln:
        hh = int(h or 1)
        adj = (J + 1 - 2 * hh + hh * (hh - 1) / J) / J
        if adj <= 0:
            return {"statistic": np.nan, "p_value": np.nan, "J": J, "lag": lag, "note": "HLN adjustment undefined"}
        stat *= math.sqrt(adj)
        df = J - 1
        p = 2 * stats.t.sf(abs(stat), df)
    else:
        p = 2 * stats.norm.sf(abs(stat))
    return {"statistic": float(stat), "p_value": float(p), "J": J, "lag": lag, "mean_diff": float(d.mean()),
            "hln": hln, "df": df}


def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
