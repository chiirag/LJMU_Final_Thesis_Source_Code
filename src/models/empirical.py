"""Empirical training-prefix distribution control (Section 5.4, Table 5.9).

At every lead the forecast distribution is the uniform empirical distribution over all
observations of the series' training prefix. CRPS is computed exactly from that
distribution (n^2 convention); quantiles for WIS and intervals come independently from the
inverse empirical CDF. The point forecast is the empirical median.
"""
from __future__ import annotations

import numpy as np

from src.data.panel import Panel
from src.evaluation.probabilistic import empirical_quantiles
from src.models.base import Forecaster, ForecastOutput, Q_LEVELS, Timer


class EmpiricalDistributionForecaster(Forecaster):
    name = "empirical_prefix"
    produces_quantiles = True

    def __init__(self, **params):
        super().__init__(**params)

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        n = view.n_series
        Q = np.zeros((n, len(Q_LEVELS), horizon))
        with Timer() as t:
            prefixes = []
            for i, x in enumerate(self.contexts(view)):
                x = x[~np.isnan(x)]
                prefixes.append(x.astype(np.float32))
                Q[i] = empirical_quantiles(x)[:, None]
        point = Q[:, list(Q_LEVELS).index(0.5), :]
        out = ForecastOutput(point=point, point_functional="empirical_median", quantiles=Q, runtime_s=t.elapsed,
                             crps_method="exact_empirical")
        out.meta["empirical_support"] = prefixes  # runner evaluates exact CRPS against realised targets
        return out
