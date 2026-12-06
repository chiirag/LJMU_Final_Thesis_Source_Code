"""Forecast-origin grids (Table 3.3) and the task table shared by all models.

Origin convention: an origin ``t`` means observations ``1..t`` (columns ``0..t-1``) are known
and the targets are periods ``t+1..t+H``. For M5, cutoff day 1,913 therefore forecasts days
1,914-1,941.

Supported grid modes (configured per dataset under ``evaluation.origins``):

``arithmetic``  common calendar grid ``start + step*j`` for ``j < count`` (every horizon)
``explicit``    common calendar grid listed per horizon
``tail``        age-aligned grid for variable-length panels: series ``i`` with length ``L_i``
                receives origins ``L_i - H - step*(count-1-j)``; only origins with at least
                ``min_train`` observations are kept ("up to ``count``" origins per horizon)

Validation origins precede the earliest test origin of *any* horizon, ``t_val + H <= t_first``,
so every validation target is observed before the first scored forecast that uses settings
chosen on it (Section 3.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.panel import Panel


@dataclass
class OriginDesign:
    dataset: str
    table: pd.DataFrame       # horizon, origin_index, series_idx, series_id, origin_time, task_group, purpose
    tasks: pd.DataFrame       # task_group, series_idx, series_id, origin_time, h_max, purpose
    common_calendar: bool


def _grid_times(spec: dict, horizon: int) -> list[int]:
    mode = spec["mode"]
    if mode == "arithmetic":
        return [int(spec["start"]) + int(spec["step"]) * j for j in range(int(spec["count"]))]
    if mode == "explicit":
        per_h = spec["horizons"]
        times = per_h.get(horizon, per_h.get(str(horizon)))
        if times is None:
            raise KeyError(f"No explicit origins for horizon {horizon}")
        if isinstance(times, dict):  # {start, stop} inclusive range
            return list(range(int(times["start"]), int(times["stop"]) + 1, int(times.get("step", 1))))
        return [int(t) for t in times]
    raise ValueError(f"Unknown grid mode {mode}")


def _validation_times(first_test: int, horizon: int, step: int, count: int, min_train: int) -> list[int]:
    times = [first_test - horizon - step * k for k in range(count)]
    return sorted(t for t in times if t >= min_train)


def build_origin_design(panel: Panel, spec: dict, horizons: list[int], include_validation: bool = True,
                        max_origins_override: int | None = None) -> OriginDesign:
    rows = []
    mode = spec["mode"]
    min_train = int(spec.get("min_train", 1))
    val_count = int(spec.get("validation_count", 0)) if include_validation else 0
    val_step = int(spec.get("validation_step", spec.get("step", 1)))
    lengths = panel.lengths.astype(int)
    if mode in ("arithmetic", "explicit"):
        grids = {}
        for H in horizons:
            times = _grid_times(spec, H)
            if max_origins_override:
                times = times[-int(max_origins_override):]
            grids[H] = times
        global_first = min(min(t) for t in grids.values())
        for H in horizons:
            for j, t in enumerate(grids[H]):
                ok = (lengths >= t + H) & (t >= min_train)
                for i in np.flatnonzero(ok):
                    rows.append((H, j, i, t, "test"))
            if val_count:
                for k, t in enumerate(_validation_times(global_first, H, val_step, val_count, min_train)):
                    ok = lengths >= t + H
                    for i in np.flatnonzero(ok):
                        rows.append((H, k, i, t, "validation"))
        table = pd.DataFrame(rows, columns=["horizon", "origin_index", "series_idx", "origin_time", "purpose"])
        table["task_group"] = table["origin_time"].astype(int)
        common = True
    elif mode == "tail":
        count = int(spec["count"])
        if max_origins_override:
            count = min(count, int(max_origins_override))
        step = int(spec["step"])
        for H in horizons:
            for i, L in enumerate(lengths):
                for j in range(count):
                    t = L - H - step * (count - 1 - j)
                    if t >= min_train:
                        rows.append((H, j, i, t, "test"))
                if val_count:
                    first = L - max(horizons) - step * (count - 1)
                    for k, t in enumerate(_validation_times(first, H, val_step, val_count, min_train)):
                        rows.append((H, k, i, t, "validation"))
        table = pd.DataFrame(rows, columns=["horizon", "origin_index", "series_idx", "origin_time", "purpose"])
        purpose_code = np.where(table["purpose"].to_numpy() == "validation", 50, 0)
        table["task_group"] = table["horizon"] * 100 + purpose_code + table["origin_index"]
        common = False
    else:
        raise ValueError(f"Unknown origin mode {mode}")
    table["series_id"] = panel.ids[table["series_idx"].to_numpy()]
    tasks = (
        table.groupby(["task_group", "series_idx", "series_id", "origin_time"], as_index=False)
        .agg(h_max=("horizon", "max"), purpose=("purpose", lambda s: ",".join(sorted(set(s)))))
    )
    return OriginDesign(panel.name, table, tasks, common)


def final_holdout_design(panel: Panel, origin: int, horizon: int) -> OriginDesign:
    """M5 final 28-day holdout (cutoff 1,941 -> days 1,942-1,969), evaluated separately."""
    ok = panel.lengths >= origin + horizon
    idx = np.flatnonzero(ok)
    table = pd.DataFrame({"horizon": horizon, "origin_index": 0, "series_idx": idx, "origin_time": origin,
                          "purpose": "final_holdout", "task_group": origin})
    table["series_id"] = panel.ids[idx]
    tasks = table[["task_group", "series_idx", "series_id", "origin_time", "purpose"]].copy()
    tasks["h_max"] = horizon
    return OriginDesign(panel.name, table, tasks, True)


def overlap_matrix(times: list[int], horizon: int) -> pd.DataFrame:
    """Shared target periods between test windows (Figure 3.2)."""
    rows = []
    for a in times:
        for b in times:
            lo, hi = max(a, b) + 1, min(a, b) + horizon
            rows.append({"origin_a": a, "origin_b": b, "shared_periods": max(0, hi - lo + 1)})
    return pd.DataFrame(rows)
