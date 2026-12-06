"""Point-forecast metrics (Section 3.4, Table 3.4).

Conventions
-----------
* error ``e = y - f`` for losses; **bias = forecast - observation** (negative = under-forecast)
* sMAPE term ``200|e| / (|f| + |y|)``; a joint zero contributes zero
* MASE = mean |e| over the selected leads / prefix seasonal scale
* RMSSE = sqrt(mean e^2 over the selected leads / prefix squared one-step scale)
* masked cells (missing target, observed-target mask) are excluded consistently

``case_metrics`` returns one row per (model, series, origin, horizon) case; the aggregation
helpers in ``src.evaluation.aggregation`` then weight eligible cases or cells as specified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def smape_terms(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    num = 200.0 * np.abs(y - f)
    den = np.abs(f) + np.abs(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den == 0, 0.0, num / den)
    return out


def relative_improvement(candidate: float, comparator: float) -> float:
    """Percentage reduction of the candidate's loss relative to the comparator (comparator denominator)."""
    if comparator == 0 or not np.isfinite(comparator):
        return np.nan
    return 100.0 * (comparator - candidate) / comparator


def rounding_bounds(candidate: float, comparator: float, decimals: int = 3) -> tuple[float, float]:
    """Range of relative gains compatible with two values printed to ``decimals`` places (Section 3.5).

    Example: 0.845 vs 0.889 gives approximately (4.84%, 5.06%).
    """
    h = 0.5 * 10 ** (-decimals)
    worst = relative_improvement(candidate + h, comparator - h)
    best = relative_improvement(candidate - h, comparator + h)
    return (min(worst, best), max(worst, best))


def materiality(gain_pct: float, threshold: float = 5.0, bounds: tuple[float, float] | None = None) -> str:
    """'Yes', 'No' or 'Borderline' against the 5% practical materiality threshold."""
    if not np.isfinite(gain_pct):
        return "Undefined"
    if bounds is not None and bounds[0] < threshold <= bounds[1]:
        return "Borderline"
    return "Yes" if gain_pct >= threshold else "No"


def case_metrics(records: pd.DataFrame, horizon: int, mask_column: str | None = None) -> pd.DataFrame:
    """Per-case point metrics for leads ``1..horizon``.

    ``records`` must contain: model, series_id, origin_id, lead, y_true, point, scale_mase,
    scale_rmsse, mase_eligible, rmsse_eligible. ``mask_column`` (bool) restricts scored cells,
    e.g. ``y_observed`` for the Car Parts observed-target mask.
    """
    r = records[records["lead"] <= horizon].copy()
    valid = np.isfinite(r["y_true"].to_numpy(dtype=float)) & np.isfinite(r["point"].to_numpy(dtype=float))
    if mask_column is not None:
        valid &= r[mask_column].fillna(False).to_numpy(dtype=bool)
    r = r[valid]
    y = r["y_true"].to_numpy(dtype=float)
    f = r["point"].to_numpy(dtype=float)
    e = y - f
    r = r.assign(abs_err=np.abs(e), sq_err=e ** 2, bias_term=f - y, smape_term=smape_terms(y, f))
    keys = ["model", "series_id", "origin_id"]
    g = r.groupby(keys, sort=False)
    out = g.agg(
        n_cells=("abs_err", "size"), mae=("abs_err", "mean"), mse=("sq_err", "mean"), bias=("bias_term", "mean"),
        smape=("smape_term", "mean"), scale_mase=("scale_mase", "first"), scale_rmsse=("scale_rmsse", "first"),
        mase_eligible=("mase_eligible", "first"), rmsse_eligible=("rmsse_eligible", "first"),
        sum_abs=("abs_err", "sum"), sum_sq=("sq_err", "sum"),
    ).reset_index()
    out["rmse"] = np.sqrt(out["mse"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mase"] = np.where(out["mase_eligible"], out["mae"] / out["scale_mase"], np.nan)
        out["rmsse"] = np.where(out["rmsse_eligible"], np.sqrt(out["mse"] / out["scale_rmsse"]), np.nan)
    out["horizon"] = horizon
    return out


def cell_scaled_errors(records: pd.DataFrame, mask_column: str | None = None) -> pd.DataFrame:
    """Cell-level absolute scaled errors (used by event-regime and lead-wise analyses)."""
    r = records.copy()
    valid = np.isfinite(r["y_true"].to_numpy(dtype=float)) & np.isfinite(r["point"].to_numpy(dtype=float))
    if mask_column is not None:
        valid &= r[mask_column].fillna(False).to_numpy(dtype=bool)
    r = r[valid]
    r["abs_err"] = np.abs(r["y_true"] - r["point"])
    r["bias_term"] = r["point"] - r["y_true"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r["scaled_abs_err"] = np.where(r["mase_eligible"], r["abs_err"] / r["scale_mase"], np.nan)
    return r
