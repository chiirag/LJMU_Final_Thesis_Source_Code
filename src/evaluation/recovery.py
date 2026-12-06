"""First-return recovery analyses (Sections 4.4, 5.3; Table 5.7; Figure 5.5).

Four-period moving-average control
----------------------------------
* forecast f_t = mean(y_{t-4}, ..., y_{t-1}); one-step error e_t = |y_t - f_t|
* a spike at t (t >= 17, 1-based, i.e. after 16 observations) requires
  y_t > median(y_{t-12..t-1}) + 3 * max(1, 1.4826 * MAD(y_{t-12..t-1}))
  and e_t > 1.10 * mean(e_{t-12..t-1}) with that pre-event mean > 0
* only the first qualifying spike with 8 follow-up observations is used per series
* first return: smallest k in 1..8 with e_{t+k} <= 1.10 * pre-event mean; otherwise censored at 8
* restricted mean = mean(min(K, 8)) with censored episodes valued at 8; cumulative return
  proportions keep censored episodes in the denominator

Model recovery after structural shifts
--------------------------------------
For each detected break (``events.detect_shifts``) and model, origins issued at or after the
break are ordered; the first origin whose mean scaled error is within ``(1 + band)`` of that
model's normal-regime baseline is the first return (counted in origins). Bands of 5%, 10%
and 20% are evaluated (proposal Section 7.9).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SpikeConfig:
    ma_window: int = 4
    min_obs: int = 16
    baseline_window: int = 12
    k_mad: float = 3.0
    min_unit: float = 1.0
    error_ratio: float = 1.10
    follow_up: int = 8
    recovery_ratio: float = 1.10


def ma_errors(y: np.ndarray, window: int = 4) -> np.ndarray:
    """One-step absolute errors of a trailing-mean forecast; NaN where undefined (0-based index)."""
    y = np.asarray(y, dtype=np.float64)
    e = np.full(len(y), np.nan)
    if len(y) <= window:
        return e
    c = np.concatenate([[0.0], np.cumsum(y)])
    f = (c[window:-1] - c[:-window - 1]) / window  # forecast for index window..n-1
    e[window:] = np.abs(y[window:] - f)
    return e


def first_spike_episode(y: np.ndarray, cfg: SpikeConfig) -> dict | None:
    y = np.asarray(y, dtype=np.float64)
    y = y[~np.isnan(y)]
    n = len(y)
    e = ma_errors(y, cfg.ma_window)
    for t in range(cfg.min_obs, n - cfg.follow_up):   # 0-based t == 1-based t+1 >= 17
        hist = y[t - cfg.baseline_window: t]
        med = np.median(hist)
        mad = 1.4826 * np.median(np.abs(hist - med))
        if not (y[t] > med + cfg.k_mad * max(cfg.min_unit, mad)):
            continue
        pre = e[t - cfg.baseline_window: t]
        if np.isnan(pre).any():
            continue
        pre_mean = pre.mean()
        if pre_mean <= 0 or not (e[t] > cfg.error_ratio * pre_mean):
            continue
        follow = e[t + 1: t + 1 + cfg.follow_up]
        hits = np.flatnonzero(follow <= cfg.recovery_ratio * pre_mean)
        if len(hits):
            return {"spike_index": t + 1, "time_to_return": int(hits[0] + 1), "censored": False, "pre_error": pre_mean}
        return {"spike_index": t + 1, "time_to_return": cfg.follow_up, "censored": True, "pre_error": pre_mean}
    return None


def km_median(times: np.ndarray, censored: np.ndarray) -> float:
    """Kaplan-Meier median of first-return time (NaN if survival never drops to 0.5)."""
    order = np.argsort(times, kind="stable")
    t, c = times[order], censored[order]
    surv, at_risk = 1.0, len(t)
    for u in np.unique(t):
        events = int(((t == u) & ~c).sum())
        if at_risk > 0 and events:
            surv *= 1 - events / at_risk
        if surv <= 0.5:
            return float(u)
        at_risk -= int((t == u).sum())
    return np.nan


def recovery_summary(episodes: pd.DataFrame, follow_up: int = 8) -> dict:
    if episodes.empty:
        return {"episodes": 0, "censored": 0, "median_time": np.nan, "restricted_mean": np.nan}
    times = episodes["time_to_return"].to_numpy(dtype=float)
    cens = episodes["censored"].to_numpy(dtype=bool)
    return {
        "episodes": int(len(episodes)),
        "censored": int(cens.sum()),
        "median_time": km_median(times, cens),
        "median_time_uncensored_only": float(np.median(times[~cens])) if (~cens).any() else np.nan,
        "restricted_mean": float(np.minimum(times, follow_up).mean()),
    }


def cumulative_return(episodes: pd.DataFrame, follow_up: int = 8) -> pd.DataFrame:
    n = len(episodes)
    rows = []
    for k in range(1, follow_up + 1):
        rec = int(((episodes["time_to_return"] <= k) & ~episodes["censored"]).sum()) if n else 0
        rows.append({"lag": k, "recovered": rec, "episodes": n, "proportion": rec / n if n else np.nan})
    return pd.DataFrame(rows)


def run_ma_recovery(Y: np.ndarray, ids: np.ndarray, lengths: np.ndarray, n_sample: int, seed: int,
                    cfg: SpikeConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample up to ``n_sample`` series with a fresh generator and extract first episodes."""
    rng = np.random.default_rng(seed)
    k = min(n_sample, Y.shape[0])
    sample = rng.choice(Y.shape[0], size=k, replace=False)
    rows = []
    for i in sample:
        ep = first_spike_episode(Y[i, : int(lengths[i])], cfg)
        if ep is not None:
            rows.append({"series_id": ids[i], **ep})
    return pd.DataFrame(rows, columns=["series_id", "spike_index", "time_to_return", "censored", "pre_error"]), sample


def model_recovery(origin_errors: pd.DataFrame, shifts: pd.DataFrame, baselines: pd.DataFrame,
                   bands=(0.05, 0.10, 0.20), min_post_origins: int = 2) -> pd.DataFrame:
    """First-return (in origins) after each break for each model.

    ``origin_errors``: model, series_id, origin_time, mean_scaled_err (one forecast case each)
    ``shifts``: series_id, break_time
    ``baselines``: model, series_id, normal_mase (falls back to the model's pooled normal error)
    """
    pooled = baselines.groupby("model")["normal_mase"].mean()
    base = baselines.set_index(["model", "series_id"])["normal_mase"]
    rows = []
    for (model, sid), g in origin_errors.groupby(["model", "series_id"]):
        brks = shifts.loc[shifts["series_id"] == sid, "break_time"].to_numpy()
        if len(brks) == 0:
            continue
        b = base.get((model, sid), np.nan)
        if not np.isfinite(b):
            b = pooled.get(model, np.nan)
        g = g.sort_values("origin_time")
        for br in brks:
            post = g[g["origin_time"] >= br]
            if len(post) < min_post_origins or not np.isfinite(b):
                continue
            for band in bands:
                ok = np.flatnonzero(post["mean_scaled_err"].to_numpy() <= (1 + band) * b)
                rows.append({"model": model, "series_id": sid, "break_time": int(br), "band": band,
                             "first_return_origins": int(ok[0] + 1) if len(ok) else len(post),
                             "censored": len(ok) == 0, "post_origins": len(post)})
    return pd.DataFrame(rows)
