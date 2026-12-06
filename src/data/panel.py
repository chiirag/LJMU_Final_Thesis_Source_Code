"""Common in-memory representation of a forecasting panel.

``Y`` is a dense ``(n_series, T)`` float32 matrix. Column ``t`` (0-based) holds the
observation at time index ``t + 1`` in the dissertation's 1-based day/week/month numbering.
An *origin* ``t`` means that columns ``0..t-1`` are observed and the forecast targets are
columns ``t..t+H-1``. Variable-length panels (Dominick) are left-aligned by series age and
NaN-padded on the right; ``lengths`` records the number of columns in each history.

``observed`` marks genuinely observed targets. For the Car Parts filled release it is False
wherever the original-gap release is missing, so both scoring masks of Section 4.4 can be
applied to the same forecast.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Panel:
    name: str
    freq: str
    season: int
    support: str  # "nonnegative" (sales/units) or "real" (signed profit)
    ids: np.ndarray
    Y: np.ndarray
    lengths: np.ndarray
    observed: np.ndarray | None = None
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    calendar: pd.DataFrame | None = None  # one row per time index when a common calendar exists
    prices: np.ndarray | None = None  # (n_series, T) effective-week sell price, NaN if unavailable
    extras: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ basic properties
    @property
    def n_series(self) -> int:
        return int(self.Y.shape[0])

    @property
    def T(self) -> int:
        return int(self.Y.shape[1])

    def observed_mask(self) -> np.ndarray:
        if self.observed is not None:
            return self.observed
        return ~np.isnan(self.Y)

    def subset(self, idx: np.ndarray) -> "Panel":
        idx = np.asarray(idx)
        return Panel(
            name=self.name, freq=self.freq, season=self.season, support=self.support,
            ids=self.ids[idx], Y=self.Y[idx], lengths=self.lengths[idx],
            observed=None if self.observed is None else self.observed[idx],
            meta=self.meta.iloc[idx].reset_index(drop=True) if len(self.meta) else self.meta,
            calendar=self.calendar,
            prices=None if self.prices is None else self.prices[idx],
            extras=dict(self.extras),
        )

    def prefix(self, i: int, t: int) -> np.ndarray:
        """Observed history of series ``i`` available at origin ``t`` (columns 0..t-1).

        Leading NaNs (before the first recorded value) are retained so that indices align
        with the panel clock; callers that need a contiguous history use ``context``.
        """
        return self.Y[i, :t]

    def context(self, i: int, t: int, max_len: int | None = None) -> np.ndarray:
        """History up to origin ``t`` with trailing padding removed, last ``max_len`` values."""
        x = self.Y[i, : min(t, int(self.lengths[i]))]
        if max_len is not None and len(x) > max_len:
            x = x[-max_len:]
        return x

    def targets(self, i: int, t: int, h: int) -> np.ndarray:
        end = min(t + h, self.T)
        out = np.full(h, np.nan, dtype=np.float64)
        out[: end - t] = self.Y[i, t:end]
        return out

    def target_observed(self, i: int, t: int, h: int) -> np.ndarray:
        mask = self.observed_mask()
        end = min(t + h, self.T)
        out = np.zeros(h, dtype=bool)
        out[: end - t] = mask[i, t:end]
        valid_len = int(self.lengths[i])
        out[max(0, valid_len - t):] = False
        return out

    def history_view(self, idx: np.ndarray, origin_times: np.ndarray) -> "Panel":
        """Leakage barrier: a subset whose targets (and prices) after each row's origin are NaN.

        Row ``k`` keeps columns ``0..origin_times[k]-1``. The calendar is retained because its
        deterministic fields are known in advance; feature code applies any publication-delay
        assumption explicitly. Forecast adapters only ever receive such views.
        """
        idx = np.asarray(idx)
        origin_times = np.asarray(origin_times, dtype=int)
        view = self.subset(idx)
        Y = view.Y.astype(np.float32, copy=True)
        cols = np.arange(Y.shape[1])[None, :]
        future = cols >= origin_times[:, None]
        Y[future] = np.nan
        view.Y = Y
        view.lengths = np.minimum(view.lengths, origin_times).astype(np.int32)
        if view.observed is not None:
            obs = view.observed.copy()
            obs[future] = False
            view.observed = obs
        if view.prices is not None:
            P = view.prices.copy()
            P[future] = np.nan
            view.prices = P
        view.extras = {**view.extras, "origin_times": origin_times}
        return view

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        arrays = {"Y": self.Y, "lengths": self.lengths, "ids": self.ids.astype(str)}
        if self.observed is not None:
            arrays["observed"] = self.observed
        if self.prices is not None:
            arrays["prices"] = self.prices
        np.savez(d / f"{self.name}_arrays.npz", **arrays)
        if len(self.meta):
            self.meta.to_parquet(d / f"{self.name}_meta.parquet", index=False)
        if self.calendar is not None:
            self.calendar.to_parquet(d / f"{self.name}_calendar.parquet", index=False)
        info = {"name": self.name, "freq": self.freq, "season": self.season, "support": self.support,
                "extras": {k: v for k, v in self.extras.items() if _jsonable(v)}}
        with open(d / f"{self.name}_info.json", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)

    @classmethod
    def load(cls, directory: str | Path, name: str, mmap: bool = False) -> "Panel":
        d = Path(directory)
        with open(d / f"{name}_info.json", "r", encoding="utf-8") as fh:
            info = json.load(fh)
        z = np.load(d / f"{name}_arrays.npz", allow_pickle=False, mmap_mode="r" if mmap else None)
        meta_p = d / f"{name}_meta.parquet"
        cal_p = d / f"{name}_calendar.parquet"
        return cls(
            name=info["name"], freq=info["freq"], season=int(info["season"]), support=info["support"],
            ids=np.asarray(z["ids"]).astype(str), Y=np.asarray(z["Y"]), lengths=np.asarray(z["lengths"]),
            observed=np.asarray(z["observed"]) if "observed" in z.files else None,
            meta=pd.read_parquet(meta_p) if meta_p.exists() else pd.DataFrame(),
            calendar=pd.read_parquet(cal_p) if cal_p.exists() else None,
            prices=np.asarray(z["prices"]) if "prices" in z.files else None,
            extras=info.get("extras", {}),
        )


def _jsonable(v: Any) -> bool:
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False


def from_ragged(values: list[np.ndarray], dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Left-align ragged series into a NaN-padded matrix; returns (Y, lengths)."""
    lengths = np.array([len(v) for v in values], dtype=np.int32)
    T = int(lengths.max()) if len(lengths) else 0
    Y = np.full((len(values), T), np.nan, dtype=dtype)
    for i, v in enumerate(values):
        Y[i, : len(v)] = v
    return Y, lengths
