"""Direct multi-horizon design matrices for pooled LightGBM.

One shared model learns every lead with ``lead`` as a predictor. A design row is
(series i, origin s, lead h): features use columns ``< s`` (plus deterministic/published
calendar fields of the target date) and the label is ``y`` at column ``s + h - 1``.

Training origins for an issue at ``t`` are ``t - H - step*k`` (k = 0..K-1) so that every
training label is observed before ``t``; for age-aligned panels each row uses its own ``t``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.panel import Panel
from src.features.exogenous import PriceVintage, calendar_block, price_block
from src.features.target_features import PrefixSums, prefix_scale, target_block


@dataclass
class FeatureSpec:
    lags: list[int]
    windows: list[int]
    window_stats: tuple[str, ...] = ("mean", "std", "zero_share")
    calendar: bool = False
    events: bool = False
    snap: bool = False
    prices: bool = False
    price_delay: int = 14
    price_change_gap: int = 28
    event_publication_lead: int | None = None
    categoricals: list[str] = field(default_factory=list)
    target_scaling: str = "none"          # "none" or "mean_abs"
    scaling_window: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpec":
        d = dict(d)
        d["window_stats"] = tuple(d.get("window_stats", ("mean", "std", "zero_share")))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class DesignBuilder:
    def __init__(self, view: Panel, spec: FeatureSpec):
        self.view = view
        self.spec = spec
        self.ps = PrefixSums(view.Y)
        self.pv = PriceVintage(view.prices, delay=spec.price_delay) if (spec.prices and view.prices is not None) else None
        self.snap = None
        if spec.snap and view.calendar is not None and "state_id" in view.meta:
            from src.data.m5 import snap_matrix
            self.snap = snap_matrix(view)
        self.cat_codes = {c: pd.Categorical(view.meta[c]).codes.astype(np.int32)
                          for c in spec.categoricals if c in view.meta}

    def _categorise(self, X: pd.DataFrame) -> None:
        """Fixed category sets so training and prediction frames share identical encodings."""
        for c, codes in self.cat_codes.items():
            X[c] = pd.Categorical(np.asarray(X[c]), categories=np.arange(int(codes.max()) + 1))

    def rows(self, row_idx: np.ndarray, s: np.ndarray, horizon: int, with_label: bool) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
        """Design for every (row, lead<=horizon); returns (X, y or None, scale per design row)."""
        spec = self.spec
        R = np.repeat(row_idx, horizon)
        S = np.repeat(s, horizon)
        lead = np.tile(np.arange(1, horizon + 1), len(row_idx))
        scale = prefix_scale(self.ps, R, S, spec.scaling_window) if spec.target_scaling == "mean_abs" else np.ones(len(R))
        feats = {"lead": lead.astype(np.float64)}
        feats.update(target_block(self.ps, R, S, spec.lags, spec.windows, spec.window_stats,
                                  scale if spec.target_scaling == "mean_abs" else None))
        target_cols = S + lead - 1
        if spec.calendar or spec.events:
            snap_rows = None
            if self.snap is not None:
                snap_rows = self.snap[R, np.clip(target_cols, 0, self.snap.shape[1] - 1)]
            cal = calendar_block(self.view.calendar, target_cols, self.view.freq, include_events=spec.events,
                                 snap_rows=snap_rows, issue_cols=S - 1, event_publication_lead=spec.event_publication_lead)
            if not spec.calendar:
                cal = {k: v for k, v in cal.items() if k in ("event_flag", "event_type", "snap")}
            feats.update(cal)
        if self.pv is not None:
            feats.update(price_block(self.pv, R, S, spec.price_change_gap))
        for c, codes in self.cat_codes.items():
            feats[c] = codes[R]
        X = pd.DataFrame(feats)
        self._categorise(X)
        y = None
        if with_label:
            y = np.full(len(R), np.nan)
            ok = target_cols < self.view.Y.shape[1]
            y[ok] = self.view.Y[R[ok], target_cols[ok]]
            y = y / scale
        return X, y, scale

    def training_set(self, issue_times: np.ndarray, horizon: int, n_origins: int, step: int,
                     min_origin: int = 1, series_fraction: float = 1.0, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Stack design rows for training origins ``t_i - H - step*k`` of every row."""
        n = self.view.n_series
        rows_all = np.arange(n)
        if series_fraction < 1.0:
            rng = np.random.default_rng(seed)
            rows_all = np.sort(rng.choice(n, size=max(1, int(round(n * series_fraction))), replace=False))
        Xs, ys, keys = [], [], []
        for k in range(n_origins):
            s = issue_times[rows_all] - horizon - step * k
            ok = s >= min_origin
            if not ok.any():
                continue
            X, y, _ = self.rows(rows_all[ok], s[ok], horizon, with_label=True)
            keep = np.isfinite(y)
            Xs.append(X[keep])
            ys.append(y[keep])
            keys.append(pd.DataFrame({"row": np.repeat(rows_all[ok], horizon)[keep], "train_origin": np.repeat(s[ok], horizon)[keep]}))
        if not Xs:
            raise ValueError("No admissible training origins; increase history or reduce n_origins/step")
        X = pd.concat(Xs, ignore_index=True)
        self._categorise(X)
        return X, np.concatenate(ys), pd.concat(keys, ignore_index=True)
