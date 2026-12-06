"""Simple point controls: zero, naive, seasonal naive and trailing moving average.

These need no parameter estimation and test whether fitting improves on persistence or on
copying the last comparable period (Section 2.2). Histories are used up to the origin only.
"""
from __future__ import annotations

import numpy as np

from src.data.panel import Panel
from src.models.base import Forecaster, ForecastOutput, Timer


def _last_valid(x: np.ndarray) -> float:
    v = x[~np.isnan(x)]
    return float(v[-1]) if len(v) else 0.0


class ZeroForecaster(Forecaster):
    name = "zero"

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        with Timer() as t:
            point = np.zeros((view.n_series, horizon))
        return ForecastOutput(point=point, point_functional="zero", runtime_s=t.elapsed)


class NaiveForecaster(Forecaster):
    name = "naive"

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        with Timer() as t:
            ctx = self.contexts(view)
            point = np.array([np.full(horizon, _last_valid(x)) for x in ctx]).reshape(len(ctx), horizon)
        return ForecastOutput(point=point, point_functional="last_value", runtime_s=t.elapsed)


class SeasonalNaiveForecaster(Forecaster):
    """Repeats the last observed seasonal cycle; falls back to naive when shorter than m."""

    name = "seasonal_naive"

    def __init__(self, season: int | None = None, **params):
        super().__init__(season=season, **params)
        self.season = season

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        m = int(self.season or view.season)
        fb = []
        with Timer() as t:
            out = np.zeros((view.n_series, horizon))
            for i, x in enumerate(self.contexts(view)):
                if len(x) >= m:
                    cycle = x[-m:]
                    cycle = np.where(np.isnan(cycle), _last_valid(x), cycle)
                    out[i] = np.array([cycle[h % m] for h in range(horizon)])
                    fb.append("none")
                else:
                    out[i] = _last_valid(x)
                    fb.append("naive_short_history")
        return ForecastOutput(point=out, point_functional="seasonal_last_value", fallback=fb, runtime_s=t.elapsed)


class MovingAverageForecaster(Forecaster):
    """Trailing mean of the last ``window`` observations held flat over the horizon."""

    def __init__(self, window: int = 28, **params):
        super().__init__(window=window, **params)
        self.window = int(window)
        self.name = f"moving_average_{self.window}"

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        with Timer() as t:
            out = np.zeros((view.n_series, horizon))
            for i, x in enumerate(self.contexts(view)):
                tail = x[-self.window:]
                tail = tail[~np.isnan(tail)]
                out[i] = tail.mean() if len(tail) else 0.0
        return ForecastOutput(point=out, point_functional="trailing_mean", runtime_s=t.elapsed)
