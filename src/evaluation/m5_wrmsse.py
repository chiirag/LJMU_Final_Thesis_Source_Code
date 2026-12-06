"""M5 WRMSSE computed at every rolling cutoff (Section 3.4, eq. 3.3, Appendix D.4).

For a cutoff ``t`` and horizon ``H``:

1. aggregate bottom forecasts and actuals to all 42,840 nodes with the summing matrix
   (aggregate point forecasts are sums of bottom forecasts);
2. node scale = mean squared one-step difference of the node history up to ``t`` after the
   node's first non-zero sale;
3. node weight = dollar revenue over days ``t-27..t`` (units x effective sell price), normalised
   within level, each level weighted 1/12;
4. WRMSSE = sum_node weight * sqrt(mean_{h<=H} e^2 / scale).

Nodes with positive weight and an undefined/zero scale are handled by an explicit, recorded
rule (``undefined_scale``): ``drop_and_renormalise`` (default) removes them and renormalises
weights within their level; ``drop`` removes them without renormalising; ``raise`` aborts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.hierarchy import Hierarchy


@dataclass
class CutoffWeights:
    origin_time: int
    weights: np.ndarray       # (n_nodes,) summing to 1 before exception handling
    scales: np.ndarray        # (n_nodes,)
    affected_weight: float    # weight mass on nodes with positive weight and undefined scale
    affected_nodes: int


def node_scales(hier: Hierarchy, Y_hist: np.ndarray) -> np.ndarray:
    """Mean squared one-step differences after the first non-zero value, per node."""
    agg = np.asarray(hier.S @ np.nan_to_num(Y_hist.astype(np.float64)))
    n_nodes, T = agg.shape
    nz = agg != 0
    first = np.where(nz.any(axis=1), nz.argmax(axis=1), T)
    d2 = np.diff(agg, axis=1) ** 2
    pos = np.arange(1, T)[None, :]
    valid = pos > first[:, None]
    counts = valid.sum(axis=1)
    sums = np.where(valid, d2, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def revenue_weights(hier: Hierarchy, Y_hist: np.ndarray, prices_hist: np.ndarray, window: int = 28) -> np.ndarray:
    units = np.nan_to_num(Y_hist[:, -window:].astype(np.float64))
    price = np.nan_to_num(prices_hist[:, -window:].astype(np.float64))
    bottom_rev = (units * price).sum(axis=1)
    node_rev = np.asarray(hier.S @ bottom_rev).ravel()
    w = np.zeros_like(node_rev)
    levels = hier.level_of_node
    n_levels = len(np.unique(levels))
    for lv in np.unique(levels):
        m = levels == lv
        tot = node_rev[m].sum()
        if tot > 0:
            w[m] = node_rev[m] / tot / n_levels
    return w


def cutoff_weights(hier: Hierarchy, Y: np.ndarray, prices: np.ndarray, t: int, window: int = 28) -> CutoffWeights:
    scales = node_scales(hier, Y[:, :t])
    weights = revenue_weights(hier, Y[:, :t], prices[:, :t], window)
    bad = (weights > 0) & ~(np.isfinite(scales) & (scales > 0))
    return CutoffWeights(t, weights, scales, float(weights[bad].sum()), int(bad.sum()))


def wrmsse_at_cutoff(hier: Hierarchy, cw: CutoffWeights, actual_bottom: np.ndarray, forecast_bottom: np.ndarray,
                     undefined_scale: str = "drop_and_renormalise") -> dict:
    """``actual_bottom`` and ``forecast_bottom`` have shape (n_bottom, H) aligned to the hierarchy."""
    A = np.asarray(hier.S @ actual_bottom.astype(np.float64))
    F = np.asarray(hier.S @ forecast_bottom.astype(np.float64))
    mse = np.mean((A - F) ** 2, axis=1)
    w = cw.weights.copy()
    ok = np.isfinite(cw.scales) & (cw.scales > 0)
    bad = (w > 0) & ~ok
    if bad.any():
        if undefined_scale == "raise":
            raise ValueError(f"{bad.sum()} weighted nodes have undefined scale at cutoff {cw.origin_time}")
        w[bad] = 0.0
        if undefined_scale == "drop_and_renormalise":
            levels = hier.level_of_node
            n_levels = len(np.unique(levels))
            for lv in np.unique(levels[bad]):
                m = levels == lv
                tot = w[m].sum()
                if tot > 0:
                    w[m] = w[m] / tot / n_levels
    rmsse = np.full(len(w), np.nan)
    rmsse[ok] = np.sqrt(mse[ok] / cw.scales[ok])
    contrib = np.where(ok, w * np.nan_to_num(rmsse), 0.0)
    level_scores = pd.Series(contrib).groupby(hier.level_of_node).sum()
    return {
        "origin_time": cw.origin_time, "wrmsse": float(contrib.sum()),
        "affected_weight": cw.affected_weight, "affected_nodes": cw.affected_nodes,
        **{f"level_{int(k)}": float(v) for k, v in level_scores.items()},
    }


def wrmsse_from_records(hier: Hierarchy, records: pd.DataFrame, Y: np.ndarray, prices: np.ndarray,
                        series_ids: np.ndarray, horizon: int, undefined_scale: str = "drop_and_renormalise",
                        require_complete: bool = True, weights_cache: dict | None = None) -> pd.DataFrame:
    """WRMSSE per cutoff for one model from long-form forecast records (common calendar grid).

    ``weights_cache`` (dict keyed by cutoff) lets several models share scale/weight computation.
    """
    pos = {s: i for i, s in enumerate(series_ids)}
    out = []
    r = records[records["lead"] <= horizon]
    for t, grp in r.groupby("origin_time"):
        t = int(t)
        F = np.full((len(series_ids), horizon), np.nan)
        rows = grp["series_id"].map(pos).to_numpy()
        F[rows, grp["lead"].to_numpy(dtype=int) - 1] = grp["point"].to_numpy(dtype=float)
        complete = bool(np.isfinite(F).all())
        if require_complete and not complete:
            out.append({"origin_time": t, "wrmsse": np.nan, "complete": False,
                        "missing_cells": int((~np.isfinite(F)).sum())})
            continue
        A = Y[:, t: t + horizon].astype(np.float64)
        if weights_cache is not None and t in weights_cache:
            cw = weights_cache[t]
        else:
            cw = cutoff_weights(hier, Y, prices, t)
            if weights_cache is not None:
                weights_cache[t] = cw
        res = wrmsse_at_cutoff(hier, cw, A, np.nan_to_num(F), undefined_scale)
        res["complete"] = complete
        res["missing_cells"] = int((~np.isfinite(F)).sum())
        out.append(res)
    return pd.DataFrame(out)
