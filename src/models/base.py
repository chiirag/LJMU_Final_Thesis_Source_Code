"""Shared forecast-output interface for every model family.

Adapters receive a *history view* (``Panel.history_view``) in which every value after the
row's origin is NaN, and return a ``ForecastOutput``. The backtest runner, not the adapter,
attaches realised targets when writing records, so an adapter cannot read future targets.

Representations
---------------
* ``point``      (n, H) point forecast; ``point_functional`` names what it estimates
* ``quantiles``  (n, 9, H) on the common grid 0.025 ... 0.975 (after any rearrangement)
* ``samples``    (n, S, H) sample trajectories with path identity preserved across leads
* ``crps``       (n, H) exact CRPS where the model's full distribution is available but not
                 representable as samples (parametric or empirical); otherwise computed by the
                 runner from ``samples``
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.panel import Panel
from src.utilities.forecast_store import QUANTILE_LEVELS

Q_LEVELS = np.array(QUANTILE_LEVELS)


@dataclass
class ForecastOutput:
    point: np.ndarray
    point_functional: str
    quantiles: np.ndarray | None = None
    quantiles_raw: np.ndarray | None = None
    samples: np.ndarray | None = None
    raw_samples: np.ndarray | None = None
    crps: np.ndarray | None = None
    crps_method: str | None = None
    fallback: list[str] | None = None
    context_length: np.ndarray | None = None
    runtime_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.point.shape[0]
        if self.fallback is None:
            self.fallback = ["none"] * n
        if self.context_length is None:
            self.context_length = np.full(n, -1, dtype=int)


class Forecaster(ABC):
    """Base class. ``name`` identifies the model in records; ``revision`` its version."""

    name: str = "base"
    revision: str = "n/a"
    is_global: bool = False      # fits one model across series (LightGBM)
    produces_samples: bool = False
    produces_quantiles: bool = False

    def __init__(self, **params: Any):
        self.params = params

    @abstractmethod
    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        """Forecast ``horizon`` steps for every row of ``view`` from its own origin."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "revision": self.revision, "params": self.params}

    @staticmethod
    def contexts(view: Panel, max_len: int | None = None, drop_leading_nan: bool = True) -> list[np.ndarray]:
        out = []
        for i in range(view.n_series):
            x = view.Y[i, : int(view.lengths[i])].astype(np.float64)
            if drop_leading_nan:
                obs = np.flatnonzero(~np.isnan(x))
                x = x[obs[0]:] if len(obs) else x[:0]
            if max_len is not None and len(x) > max_len:
                x = x[-max_len:]
            out.append(x)
        return out


def apply_support(arr: np.ndarray | None, support: str) -> np.ndarray | None:
    """Non-negative support for sales/units: floor at zero; signed profit is left unchanged."""
    if arr is None or support != "nonnegative":
        return arr
    return np.maximum(arr, 0.0)


def quantiles_from_samples(samples: np.ndarray, levels: np.ndarray = Q_LEVELS) -> np.ndarray:
    """(n, S, H) samples -> (n, 9, H) empirical quantiles (linear interpolation, numpy default)."""
    return np.transpose(np.quantile(samples, levels, axis=1), (1, 0, 2))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
        return False
