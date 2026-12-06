"""Chapter 4 archive profiles and exploratory analyses (Tables 4.1-4.3, Figures 4.1-4.4, D.1).

All statistics describe the supplied releases (full archives, not the benchmark sample):
M5 training days 1..1,941; complete Dominick profit file; both Car Parts releases.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.data.hierarchy import build_m5_hierarchy
from src.data.monash import car_parts_original_matrix
from src.evaluation.intermittency import classify_panel
from src.experiments import common
from src.utilities.io import write_json, write_parquet


def _cells(Y: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    cols = np.arange(Y.shape[1])[None, :]
    return np.where(cols < lengths[:, None], Y, np.nan)


def archive_profile(name: str, Y: np.ndarray, lengths: np.ndarray) -> dict:
    X = _cells(Y, lengths)
    obs = X[~np.isnan(X)]
    return {"panel": name, "series": int(Y.shape[0]), "cells": int(obs.size),
            "zero_pct": float(np.mean(obs == 0) * 100), "negative_cells": int(np.sum(obs < 0)),
            "mean": float(obs.mean()), "median": float(np.median(obs)),
            "min_length": int(lengths.min()), "max_length": int(lengths.max())}


def exposure_adjusted_zeros(Y: np.ndarray) -> dict:
    """Zero share on the full grid and after trimming each history before its first sale."""
    pos = Y > 0
    first = np.where(pos.any(axis=1), pos.argmax(axis=1), Y.shape[1])
    exposed = np.arange(Y.shape[1])[None, :] >= first[:, None]
    zeros_full = int((Y == 0).sum())
    zeros_exp = int(((Y == 0) & exposed).sum())
    return {"zeros_full_grid": zeros_full, "cells_full_grid": int(Y.size), "zero_pct_full_grid": 100 * zeros_full / Y.size,
            "zeros_exposed": zeros_exp, "cells_exposed": int(exposed.sum()),
            "zero_pct_exposed": 100 * zeros_exp / max(int(exposed.sum()), 1),
            "series_never_sold": int((first == Y.shape[1]).sum())}


def car_parts_missingness(filled: np.ndarray, original: np.ndarray) -> dict:
    miss = np.isnan(original)
    refill = np.where(miss, 0.0, original)
    observed = ~miss
    zeros_filled = filled == 0
    return {"missing_cells": int(miss.sum()), "series_with_missing": int(miss.any(axis=1).sum()),
            "zero_fill_reproduces_filled_release": bool(np.array_equal(refill, filled)),
            "zero_cells_filled": int(zeros_filled.sum()), "observed_zero_cells": int((zeros_filled & observed).sum()),
            "zero_pct_filled": float(zeros_filled.mean() * 100), "observed_cells": int(observed.sum()),
            "zero_pct_observed": float((original[observed] == 0).mean() * 100)}


def lag_correlation(x: np.ndarray, m: int, min_pairs: int = 3) -> float:
    x = x[~np.isnan(x)]
    if len(x) <= m:
        return np.nan
    a, b = x[m:], x[:-m]
    if len(a) < min_pairs or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def variation_table(name: str, Y: np.ndarray, lengths: np.ndarray, m: int) -> tuple[dict, pd.DataFrame]:
    rows = []
    for i in range(Y.shape[0]):
        x = Y[i, : int(lengths[i])].astype(float)
        x = x[~np.isnan(x)]
        rows.append((np.mean(x == 0) * 100, np.std(x, ddof=0), lag_correlation(x, m)))
    df = pd.DataFrame(rows, columns=["zero_share", "sd", "seasonal_corr"])
    q = lambda s: "{:.2f} / {:.2f} / {:.2f}".format(*np.nanpercentile(s, [25, 50, 75]))  # noqa: E731
    summ = {"panel": name, "zero_share_q": q(df["zero_share"]), "sd_q": q(df["sd"]),
            "seasonal_corr_q": q(df["seasonal_corr"].dropna()), "eligible_for_correlation": int(df["seasonal_corr"].notna().sum()),
            **{f"zero_share_{p}": float(np.nanpercentile(df["zero_share"], p)) for p in (25, 50, 75)},
            **{f"sd_{p}": float(np.nanpercentile(df["sd"], p)) for p in (25, 50, 75)},
            **{f"seasonal_corr_{p}": float(np.nanpercentile(df["seasonal_corr"].dropna(), p)) for p in (25, 50, 75)}}
    return summ, df


def level_change(name: str, Y: np.ndarray, lengths: np.ndarray) -> tuple[dict, np.ndarray]:
    diffs = []
    for i in range(Y.shape[0]):
        x = Y[i, : int(lengths[i])].astype(float)
        k = len(x) // 4
        if k == 0:
            continue
        diffs.append(np.nanmean(x[-k:]) - np.nanmean(x[:k]))
    d = np.array(diffs)
    return {"panel": name, "q1": float(np.percentile(d, 25)), "median": float(np.median(d)),
            "q3": float(np.percentile(d, 75)), "positive_pct": float(np.mean(d > 0) * 100), "series": len(d)}, d


def event_day_comparison(Y: np.ndarray, calendar: pd.DataFrame, last_day: int = 1941, window: int = 28) -> tuple[dict, pd.DataFrame]:
    """Calendar-event days vs event-free same-weekday days within +/-28 days (catalogue mean)."""
    daily = np.nanmean(Y[:, :last_day], axis=0)
    cal = calendar.iloc[:last_day]
    ev = cal["has_event"].to_numpy(bool)
    wd = cal["date"].dt.weekday.to_numpy()
    rows = []
    for d in np.flatnonzero(ev):
        lo, hi = max(0, d - window), min(last_day - 1, d + window)
        comp = [k for k in range(lo, hi + 1) if k != d and wd[k] == wd[d] and not ev[k]]
        if comp:
            rows.append({"day": d + 1, "date": cal["date"].iloc[d], "event": cal["event_name_1"].iloc[d],
                         "event_mean": daily[d], "comparison_mean": daily[comp].mean(), "n_comparison": len(comp),
                         "difference": daily[d] - daily[comp].mean()})
    df = pd.DataFrame(rows)
    return {"event_dates": len(df), "mean_difference": float(df["difference"].mean()),
            "q1": float(df["difference"].quantile(0.25)), "q3": float(df["difference"].quantile(0.75))}, df


def acf_summary(name: str, Y: np.ndarray, lengths: np.ndarray, max_lag: int) -> pd.DataFrame:
    """Median (across series) autocorrelation at lags 1..max_lag (descriptive seasonality check)."""
    out = np.full((Y.shape[0], max_lag), np.nan)
    for i in range(Y.shape[0]):
        x = Y[i, : int(lengths[i])].astype(float)
        x = x[~np.isnan(x)]
        if len(x) <= max_lag + 2 or np.std(x) == 0:
            continue
        x = x - x.mean()
        den = np.dot(x, x)
        out[i] = [np.dot(x[k:], x[:-k]) / den for k in range(1, max_lag + 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame({"panel": name, "lag": np.arange(1, max_lag + 1), "median_acf": np.nanmedian(out, axis=0),
                             "q1": np.nanpercentile(out, 25, axis=0), "q3": np.nanpercentile(out, 75, axis=0)})


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    out_dir = common.metrics_dir(cfg) / "eda"
    m5 = common.panel(cfg, "m5", "profile")
    dom = common.panel(cfg, "dominick", "profile")
    cp = common.panel(cfg, "car_parts", "profile")
    Ym5 = m5.Y[:, :1941]
    L_m5 = np.full(m5.n_series, 1941)
    panels = {"M5": (Ym5, L_m5, 7), "Dominick": (dom.Y, dom.lengths, 52), "Car Parts": (cp.Y, cp.lengths, 12)}
    res: dict[str, pd.DataFrame] = {}
    res["table_4_1"] = pd.DataFrame([archive_profile(k, *v[:2]) for k, v in panels.items()])
    v_rows, per_series = [], []
    for k, (Y, L, m) in panels.items():
        summ, df = variation_table(k, Y, L, m)
        v_rows.append(summ)
        per_series.append(df.assign(panel=k))
    res["table_4_2"] = pd.DataFrame(v_rows)
    res["zero_share_per_series"] = pd.concat(per_series, ignore_index=True)
    lc_rows, lc_vals = [], []
    for k, (Y, L, _) in panels.items():
        s, d = level_change(k, Y, L)
        lc_rows.append(s)
        lc_vals.append(pd.DataFrame({"panel": k, "level_change": d}))
    res["table_4_3"] = pd.DataFrame(lc_rows)
    res["level_change_values"] = pd.concat(lc_vals, ignore_index=True)
    res["m5_exposure_zeros"] = pd.DataFrame([exposure_adjusted_zeros(Ym5)])
    original = car_parts_original_matrix(cfg["paths"]["raw"], cp.ids)
    res["car_parts_missingness"] = pd.DataFrame([car_parts_missingness(cp.Y.astype(float), original.astype(float))])
    ev_summary, ev_df = event_day_comparison(m5.Y, m5.calendar)
    res["m5_event_days_summary"] = pd.DataFrame([ev_summary])
    res["m5_event_days"] = ev_df
    cls = []
    for k, (Y, L, _) in (("M5", panels["M5"]), ("Car Parts", panels["Car Parts"])):
        ids = m5.ids if k == "M5" else cp.ids
        c = classify_panel(Y, ids, L, exposure="full_grid")
        cls.append(c.assign(panel=k, exposure="full_grid"))
        c2 = classify_panel(Y, ids, L, exposure="from_first_positive")
        cls.append(c2.assign(panel=k, exposure="from_first_positive"))
    res["adi_cv2"] = pd.concat(cls, ignore_index=True)
    res["adi_cv2_counts"] = res["adi_cv2"].groupby(["panel", "exposure", "demand_class"]).size().rename("series").reset_index()
    res["acf"] = pd.concat([acf_summary(k, Y, L, 2 * m if m < 52 else 60) for k, (Y, L, m) in panels.items()])
    hier = build_m5_hierarchy(m5.meta)
    res["table_D_1"] = hier.node_counts()
    res["representative_rows"] = pd.DataFrame({"panel": list(panels), "row_index_1_based": 42,
                                               "series_id": [m5.ids[41], dom.ids[41], cp.ids[41]]})
    for k, df in res.items():
        write_parquet(df.reset_index(drop=True), out_dir / f"{k}.parquet")
    write_json({"m5_daily_trace_days": 112, "row": 42}, out_dir / "figure_4_1_spec.json")
    return res
