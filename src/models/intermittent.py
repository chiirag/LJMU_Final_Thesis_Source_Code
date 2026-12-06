"""Croston, Syntetos-Boylan approximation (SBA) and Teunter-Syntetos-Babai (TSB).

Implementation follows Section 4.4 and Appendix D.1:

* methods start at the first positive observation and retain the length of the leading gap
  (the initial interval is the 1-based position of the first positive demand);
* smoothing constants default to 0.1 (gamma for Croston/SBA; alpha, beta for TSB);
* Croston forecasts z / a, held flat; SBA multiplies by (1 - gamma/2);
* TSB updates the occurrence probability p every period and the size z on positive demand,
  forecasting p * z; its initial p is 1 / (leading gap + 1);
* a history with no positive observation yields a zero forecast.
"""
from __future__ import annotations

import numpy as np

from src.data.panel import Panel
from src.models.base import Forecaster, ForecastOutput, Timer


def croston_rate(x: np.ndarray, gamma: float = 0.1) -> float:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    pos = np.flatnonzero(x > 0)
    if len(pos) == 0:
        return 0.0
    first = pos[0]
    z = x[first]
    a = float(first + 1)
    q = 1
    for v in x[first + 1:]:
        if v > 0:
            z += gamma * (v - z)
            a += gamma * (q - a)
            q = 1
        else:
            q += 1
    return z / a


def tsb_rate(x: np.ndarray, alpha: float = 0.1, beta: float = 0.1) -> float:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    pos = np.flatnonzero(x > 0)
    if len(pos) == 0:
        return 0.0
    first = pos[0]
    z = x[first]
    p = 1.0 / (first + 1)
    for v in x[first + 1:]:
        if v > 0:
            p += beta * (1.0 - p)
            z += alpha * (v - z)
        else:
            p += beta * (0.0 - p)
    return p * z


class CrostonForecaster(Forecaster):
    name = "croston"

    def __init__(self, gamma: float = 0.1, variant: str = "croston", **params):
        super().__init__(gamma=gamma, variant=variant, **params)
        self.gamma = float(gamma)
        self.variant = variant
        self.name = variant

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        with Timer() as t:
            rates = np.array([croston_rate(x, self.gamma) for x in self.contexts(view, drop_leading_nan=False)])
            if self.variant == "sba":
                rates = rates * (1.0 - self.gamma / 2.0)
            point = np.repeat(rates[:, None], horizon, axis=1)
        return ForecastOutput(point=point, point_functional="demand_rate", runtime_s=t.elapsed)


class TSBForecaster(Forecaster):
    name = "tsb"

    def __init__(self, alpha: float = 0.1, beta: float = 0.1, **params):
        super().__init__(alpha=alpha, beta=beta, **params)
        self.alpha, self.beta = float(alpha), float(beta)

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        with Timer() as t:
            rates = np.array([tsb_rate(x, self.alpha, self.beta) for x in self.contexts(view, drop_leading_nan=False)])
            point = np.repeat(rates[:, None], horizon, axis=1)
        return ForecastOutput(point=point, point_functional="expected_demand", runtime_s=t.elapsed)
