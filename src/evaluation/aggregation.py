"""Horizon selection, common-case masks, aggregation, rankings and materiality.

Aggregation rules (Section 4.4 / Appendix F.1):
* MASE/RMSSE/sMAPE: each eligible series-origin case receives equal weight (``case``), or
  origins are averaged within series first (``series``) for an equal-series estimand
* MAE/RMSE/bias: each eligible target cell receives equal weight (pooled cells)
* comparisons use a common-case mask across the compared models unless disabled, and
  completion/eligibility denominators are always reported
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import case_metrics, materiality, relative_improvement, rounding_bounds


def records_for_horizon(records: pd.DataFrame, design_table: pd.DataFrame, horizon: int,
                        purpose: str = "test") -> pd.DataFrame:
    """Restrict long-form records to the (series, origin) cases of one horizon's grid."""
    keys = design_table[(design_table["horizon"] == horizon) & (design_table["purpose"] == purpose)][
        ["series_id", "task_group", "origin_index"]].rename(columns={"task_group": "origin_id"})
    r = records.merge(keys, on=["series_id", "origin_id"], how="inner")
    return r[r["lead"] <= horizon]


def common_case_mask(cases: pd.DataFrame, models: list[str], value_col: str = "mae") -> pd.DataFrame:
    ok = cases[cases["model"].isin(models) & np.isfinite(cases[value_col])]
    counts = ok.groupby(["series_id", "origin_id"])["model"].nunique()
    keep = counts[counts == len(models)].index
    return cases.set_index(["series_id", "origin_id"]).loc[lambda d: d.index.isin(keep)].reset_index()


def aggregate_cases(cases: pd.DataFrame, weighting: str = "case") -> pd.DataFrame:
    """Dataset-level point scores per model from case metrics."""
    rows = []
    for model, g in cases.groupby("model"):
        n_cells = g["n_cells"].sum()
        mae_pooled = g["sum_abs"].sum() / n_cells if n_cells else np.nan
        rmse_pooled = np.sqrt(g["sum_sq"].sum() / n_cells) if n_cells else np.nan
        bias_pooled = (g["bias"] * g["n_cells"]).sum() / n_cells if n_cells else np.nan
        el = g[g["mase_eligible"].astype(bool)]
        if weighting == "series":
            mase = el.groupby("series_id")["mase"].mean().mean()
            rmsse = g[g["rmsse_eligible"].astype(bool)].groupby("series_id")["rmsse"].mean().mean()
            smape = g.groupby("series_id")["smape"].mean().mean()
        else:
            mase = el["mase"].mean()
            rmsse = g.loc[g["rmsse_eligible"].astype(bool), "rmsse"].mean()
            smape = g["smape"].mean()
        rows.append({
            "model": model, "n_cases": len(g), "n_mase_eligible": len(el), "n_cells": int(n_cells),
            "mase_eligibility_rate": len(el) / len(g) if len(g) else np.nan,
            "mae": mae_pooled, "rmse": rmse_pooled, "bias": bias_pooled, "mase": mase, "rmsse": rmsse,
            "smape": smape, "case_mean_mae": g["mae"].mean(), "case_mean_rmse": g["rmse"].mean(),
        })
    return pd.DataFrame(rows)


def point_scores(records: pd.DataFrame, design_table: pd.DataFrame, horizons: list[int], models: list[str] | None = None,
                 mask_column: str | None = None, common_cases: bool = True, weighting: str = "case",
                 expected_cases: dict[int, int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (aggregate scores per model x horizon, case-level metrics)."""
    all_cases, all_aggs = [], []
    for H in horizons:
        r = records_for_horizon(records, design_table, H)
        if models is not None:
            r = r[r["model"].isin(models)]
        cases = case_metrics(r, H, mask_column=mask_column)
        mlist = sorted(cases["model"].unique())
        scored = common_case_mask(cases, mlist) if (common_cases and len(mlist) > 1) else cases
        agg = aggregate_cases(scored, weighting)
        agg["horizon"] = H
        n_design = int(((design_table["horizon"] == H) & (design_table["purpose"] == "test")).sum())
        produced = cases.groupby("model").size()
        agg["n_design_cases"] = expected_cases.get(H, n_design) if expected_cases else n_design
        agg["n_produced_cases"] = agg["model"].map(produced).fillna(0).astype(int)
        agg["completion_rate"] = agg["n_produced_cases"] / agg["n_design_cases"]
        agg["common_cases"] = bool(common_cases and len(mlist) > 1)
        all_aggs.append(agg)
        cases["horizon"] = H
        all_cases.append(cases)
    return pd.concat(all_aggs, ignore_index=True), pd.concat(all_cases, ignore_index=True)


def lead_profile(records: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute and scaled error by forecast lead (per model)."""
    r = records[np.isfinite(records["y_true"]) & np.isfinite(records["point"])].copy()
    r["abs_err"] = (r["y_true"] - r["point"]).abs()
    r["scaled"] = np.where(r["mase_eligible"], r["abs_err"] / r["scale_mase"], np.nan)
    return r.groupby(["model", "lead"]).agg(mae=("abs_err", "mean"), mean_scaled=("scaled", "mean")).reset_index()


def by_group(cases: pd.DataFrame, groups: pd.DataFrame, key: str = "series_id", group_col: str = "demand_class",
             value: str = "mase") -> pd.DataFrame:
    """Aggregate case scores by a series-level grouping (e.g. demand class, store, hierarchy level)."""
    m = cases.merge(groups[[key, group_col]], on=key, how="left")
    return m.groupby(["model", "horizon", group_col])[value].agg(["mean", "count"]).reset_index()


def rank_models(scores: pd.DataFrame, metric: str, by: list[str]) -> pd.DataFrame:
    out = scores.copy()
    out[f"rank_{metric}"] = out.groupby(by)[metric].rank(method="min")
    return out


def contrasts(scores: pd.DataFrame, pairs: list[dict], metric: str = "mase", threshold: float = 5.0,
              decimals: int = 3) -> pd.DataFrame:
    """Arithmetic contrasts of aggregate means (Table 5.3) with rounding-bound materiality."""
    rows = []
    for p in pairs:
        sel = scores[(scores["dataset"] == p["dataset"]) & (scores["horizon"] == int(p["horizon"]))]
        a = sel.loc[sel["model"] == p["model_a"], metric]
        b = sel.loc[sel["model"] == p["model_b"], metric]
        if a.empty or b.empty:
            rows.append({**p, "a": np.nan, "b": np.nan, "difference": np.nan, "gain_pct": np.nan,
                         "gain_lower": np.nan, "gain_upper": np.nan, "material": "Unavailable"})
            continue
        av, bv = float(a.iloc[0]), float(b.iloc[0])
        gain = relative_improvement(av, bv)
        lo, hi = rounding_bounds(round(av, decimals), round(bv, decimals), decimals)
        rows.append({**p, "a": av, "b": bv, "difference": av - bv, "gain_pct": gain, "gain_lower": lo,
                     "gain_upper": hi, "material": materiality(gain, threshold, (lo, hi))})
    return pd.DataFrame(rows)
