"""Prefix-only training scales for MASE and RMSSE (Section 3.3-3.4).

MASE denominator: mean absolute seasonal difference ``|y_t - y_{t-m}|`` over the training
prefix (m = 7, 52, 12). RMSSE denominator: mean squared one-step difference; for M5 it
starts at the first non-zero sale ("after the node begins selling").

A scale that is zero, non-finite or undefined (prefix shorter than m + 1) makes the case
ineligible for the scaled score; it can still contribute to MAE/RMSE. Adding a constant to
the scale is deliberately not offered because it changes the estimand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panel import Panel


def _trim(x: np.ndarray, start: str) -> np.ndarray:
    x = x[~np.isnan(x)] if start == "drop_missing" else x
    if start == "first_nonzero":
        nz = np.flatnonzero(np.nan_to_num(x) != 0)
        return x[nz[0]:] if len(nz) else x[:0]
    if start == "first_observation":
        obs = np.flatnonzero(~np.isnan(x))
        return x[obs[0]:] if len(obs) else x[:0]
    return x


def seasonal_abs_scale(prefix: np.ndarray, m: int, start: str = "first_observation") -> float:
    x = _trim(np.asarray(prefix, dtype=np.float64), start)
    if len(x) <= m:
        return np.nan
    d = np.abs(x[m:] - x[:-m])
    d = d[~np.isnan(d)]
    return float(d.mean()) if len(d) else np.nan


def squared_step_scale(prefix: np.ndarray, start: str = "first_nonzero") -> float:
    x = _trim(np.asarray(prefix, dtype=np.float64), start)
    if len(x) < 2:
        return np.nan
    d = np.diff(x)
    d = d[~np.isnan(d)]
    return float(np.mean(d ** 2)) if len(d) else np.nan


def compute_task_scales(panel: Panel, tasks: pd.DataFrame, mase_start: str = "first_observation",
                        rmsse_start: str = "first_nonzero", short_history: str = "exclude") -> pd.DataFrame:
    """Scales for each (series, origin) task; ``short_history='nonseasonal'`` falls back to m=1."""
    m = panel.season
    out = []
    for row in tasks.itertuples(index=False):
        prefix = panel.Y[row.series_idx, : row.origin_time]
        s_m = seasonal_abs_scale(prefix, m, mase_start)
        s_fallback = False
        if not np.isfinite(s_m) and short_history == "nonseasonal":
            s_m = seasonal_abs_scale(prefix, 1, mase_start)
            s_fallback = True
        s_r = squared_step_scale(prefix, rmsse_start)
        out.append((row.task_group, row.series_id, row.origin_time, len(prefix), s_m, s_r, s_fallback))
    df = pd.DataFrame(out, columns=["origin_id", "series_id", "origin_time", "prefix_len", "scale_mase",
                                    "scale_rmsse", "mase_scale_fallback"])
    df["mase_eligible"] = np.isfinite(df["scale_mase"]) & (df["scale_mase"] > 0)
    df["rmsse_eligible"] = np.isfinite(df["scale_rmsse"]) & (df["scale_rmsse"] > 0)
    return df
