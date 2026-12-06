"""Retrospective demand-regime labels for RQ2 (Section 3.5, proposal Section 7.9).

Regimes are attached to *target cells* (series, target period) and are used **only** for
evaluation. Nothing in this module is imported by forecast-generation code; a test asserts
that separation (``tests/test_regime_separation.py``).

Definitions (parameters fixed in ``configs/evaluation.yaml`` before any test scoring):

* **scheduled** (M5 only): the target day carries a calendar event (``event_name_1/2``);
  optionally widened by ``scheduled_window`` days on either side.
* **shock** (all panels, unannounced): robust z-score of ``y_t`` against the median and scaled
  MAD of the preceding ``window`` observations exceeds ``z_threshold`` and the absolute
  deviation is at least ``min_abs`` native units; scheduled days are excluded. Detection uses
  past values only, but labels are still treated as retrospective.
* **shift** (persistent structural change): change points from PELT (or, by default for
  speed on 30,490 daily series, binary segmentation) with an L2 (mean-shift) cost and penalty ``penalty_factor * log(n) * sigma^2`` (sigma from first differences,
  robust), kept when the level change is at least ``min_level_change`` pooled SDs and both
  segments have ``min_segment`` observations. The ``persist_window`` periods from the break
  form the shift regime.
* **normal**: cells in none of the above and outside ``guard`` periods after a shock.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EventConfig:
    shock_window: int
    z_threshold: float = 3.5
    min_abs: float = 1.0
    guard: int = 2
    penalty_factor: float = 2.0
    min_segment: int = 8
    min_level_change: float = 1.0
    persist_window: int = 28
    scheduled_window: int = 0
    method: str = "binseg"  # "binseg" (fast, greedy) or "pelt" (optimal partitioning)


# ---------------------------------------------------------------- PELT (mean shift, L2 cost)
def pelt_mean(x: np.ndarray, penalty: float, min_size: int = 2) -> list[int]:
    """Optimal partitioning with pruning (Killick et al., 2012) for changes in mean.

    Returns change-point indices ``c`` such that a new segment starts at ``x[c]``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2 * min_size:
        return []
    s1 = np.concatenate([[0.0], np.cumsum(x)])
    s2 = np.concatenate([[0.0], np.cumsum(x ** 2)])

    def cost(a: int, b: int) -> float:  # segment x[a:b]
        m = b - a
        seg = s1[b] - s1[a]
        return (s2[b] - s2[a]) - seg * seg / m

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    R = [0]
    for t in range(min_size, n + 1):
        cand = [s for s in R if t - s >= min_size]
        vals = np.array([F[s] + cost(s, t) + penalty for s in cand])
        k = int(np.argmin(vals))
        F[t] = vals[k]
        last[t] = cand[k]
        R = [s for s in R if (t - s < min_size) or (F[s] + cost(s, t) <= F[t])]
        R.append(t)
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def binseg_mean(x: np.ndarray, penalty: float, min_size: int = 2, max_breaks: int = 10) -> list[int]:
    """Binary segmentation for mean changes with the same penalised L2 criterion (vectorised).

    A split is accepted when it reduces the segment cost by more than ``penalty``. Faster than
    PELT for long panels; approximate (greedy) rather than optimal.
    """
    x = np.asarray(x, dtype=np.float64)
    out: list[int] = []
    stack = [(0, len(x))]
    while stack and len(out) < max_breaks:
        a, b = stack.pop()
        seg = x[a:b]
        m = len(seg)
        if m < 2 * min_size:
            continue
        c1 = np.cumsum(seg)
        c2 = np.cumsum(seg ** 2)
        total = c2[-1] - c1[-1] ** 2 / m
        k = np.arange(min_size, m - min_size + 1)
        left = c2[k - 1] - c1[k - 1] ** 2 / k
        right = (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (m - k)
        gain = total - (left + right)
        j = int(np.argmax(gain))
        if gain[j] > penalty:
            c = a + int(k[j])
            out.append(c)
            stack.extend([(a, c), (c, b)])
    return sorted(out)


def detect_shifts(x: np.ndarray, cfg: EventConfig) -> list[dict]:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2 * cfg.min_segment:
        return []
    d = np.diff(x)
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2.0)
    sigma2 = max(mad ** 2, 1e-12) if mad > 0 else max(np.var(x), 1e-12)
    pen = cfg.penalty_factor * np.log(n) * sigma2
    if cfg.method == "pelt":
        cps = pelt_mean(x, pen, cfg.min_segment)
    else:
        cps = binseg_mean(x, pen, cfg.min_segment)
    bounds = [0, *cps, n]
    out = []
    for k, c in enumerate(cps):
        a, b = bounds[k], bounds[k + 2]
        before, after = x[a:c], x[c:b]
        pooled = np.sqrt((before.var() * len(before) + after.var() * len(after)) / (len(before) + len(after)))
        change = after.mean() - before.mean()
        size = abs(change) / pooled if pooled > 0 else (np.inf if change != 0 else 0.0)
        if size >= cfg.min_level_change:
            out.append({"break_index": int(c), "level_change": float(change), "standardised_change": float(size)})
    return out


def detect_shocks(x: np.ndarray, cfg: EventConfig, scheduled: np.ndarray | None = None) -> np.ndarray:
    """Boolean array marking shock periods in ``x`` (index aligned with ``x``); vectorised."""
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.asarray(x, dtype=np.float64)
    n, w = len(x), cfg.shock_window
    flags = np.zeros(n, dtype=bool)
    if n <= w:
        return flags
    win = sliding_window_view(x[:-1], w)          # row k covers x[k : k+w], predicting x[k+w]
    target = x[w:]
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(win, axis=1)
            mad = 1.4826 * np.nanmedian(np.abs(win - med[:, None]), axis=1)
        n_obs = np.sum(~np.isnan(win), axis=1)
        dev = np.abs(target - med)
        denom = np.maximum(np.nan_to_num(mad), cfg.min_abs)
        hit = (n_obs >= max(3, w // 2)) & ~np.isnan(target) & (dev >= cfg.min_abs) & (dev / denom > cfg.z_threshold)
    flags[w:] = hit
    if scheduled is not None:
        flags &= ~scheduled[:n]
    return flags


def label_panel(Y: np.ndarray, ids: np.ndarray, lengths: np.ndarray, cfg: EventConfig,
                scheduled_days: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cell labels for every non-normal cell, list of shift events).

    ``scheduled_days`` is a boolean vector over the panel clock (M5 calendar events).
    Cells not present in the returned label frame are ``normal``.
    """
    rows, shifts = [], []
    sched = None
    if scheduled_days is not None:
        sched = scheduled_days.copy()
        if cfg.scheduled_window > 0:
            idx = np.flatnonzero(scheduled_days)
            for k in range(1, cfg.scheduled_window + 1):
                sched[np.clip(idx - k, 0, len(sched) - 1)] = True
                sched[np.clip(idx + k, 0, len(sched) - 1)] = True
    for i in range(Y.shape[0]):
        L = int(lengths[i])
        x = Y[i, :L].astype(np.float64)
        if sched is not None:
            for t in np.flatnonzero(sched[:L]):
                rows.append((ids[i], t + 1, "scheduled"))
        shock = detect_shocks(x, cfg, sched)
        for t in np.flatnonzero(shock):
            rows.append((ids[i], t + 1, "shock"))
            for g in range(1, cfg.guard + 1):
                if t + g < L:
                    rows.append((ids[i], t + g + 1, "guard"))
        for ev in detect_shifts(x, cfg):
            c = ev["break_index"]
            shifts.append({"series_id": ids[i], "break_time": c + 1, **ev})
            for t in range(c, min(L, c + cfg.persist_window)):
                rows.append((ids[i], t + 1, "shift"))
    labels = pd.DataFrame(rows, columns=["series_id", "target_time", "regime"])
    priority = {"scheduled": 0, "shock": 1, "shift": 2, "guard": 3}
    labels["p"] = labels["regime"].map(priority)
    labels = labels.sort_values("p").drop_duplicates(["series_id", "target_time"]).drop(columns="p")
    return labels.reset_index(drop=True), pd.DataFrame(shifts)


def attach_regimes(cells: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    out = cells.merge(labels, on=["series_id", "target_time"], how="left")
    out["regime"] = out["regime"].fillna("normal")
    return out


def degradation_table(cells: pd.DataFrame, model_groups: dict[str, list[str]], regimes=("scheduled", "shock", "shift"),
                      value: str = "scaled_abs_err") -> pd.DataFrame:
    """Event-to-normal ratios of mean scaled absolute error per model group and regime."""
    rows = []
    for group, models in model_groups.items():
        g = cells[cells["model"].isin(models)]
        normal = g.loc[g["regime"] == "normal", value].mean()
        row = {"model_group": group, "models": ",".join(models), "normal_mase": normal,
               "normal_cells": int((g["regime"] == "normal").sum())}
        for reg in regimes:
            sel = g[g["regime"] == reg]
            row[f"{reg}_mase"] = sel[value].mean()
            row[f"{reg}_ratio"] = sel[value].mean() / normal if normal and np.isfinite(normal) else np.nan
            row[f"{reg}_cells"] = int(len(sel))
            row[f"{reg}_bias"] = sel["bias_term"].mean() if "bias_term" in sel else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def event_counts(labels: pd.DataFrame, shifts: pd.DataFrame, dataset: str) -> pd.DataFrame:
    c = labels.groupby("regime").agg(cells=("target_time", "size"), series=("series_id", "nunique")).reset_index()
    c["dataset"] = dataset
    if len(shifts):
        c = pd.concat([c, pd.DataFrame([{"regime": "shift_events", "cells": len(shifts),
                                          "series": shifts["series_id"].nunique(), "dataset": dataset}])])
    return c
