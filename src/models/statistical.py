"""Local ARIMA and ETS with AICc selection, admissibility checks, fallbacks and failure logging.

ARIMA (Section 3.3, Table E.1)
    Regular orders p, q in 0..3 and d in 0..2 (48 triples) with a constant when d = 0.
    ``d_selection='aicc'`` ranks all 48 triples by AICc as described in the dissertation;
    ``d_selection='kpss'`` chooses d by repeated KPSS tests first (Hyndman-Khandakar), which
    keeps information criteria comparable across candidates. Stationarity/invertibility
    are enforced and convergence is required; a seasonal ARIMA is not fitted (proposal 7.5).
    Fallback hierarchy: primary search -> ARIMA(0,1,1) -> ARIMA(0,1,0) -> prefix mean.

ETS (Hyndman et al., 2002)
    Error {A, M} x trend {N, A, Ad} x season {N, A, M}, season m = 7/52/12 when the prefix
    holds at least two full cycles; multiplicative components only for strictly positive
    prefixes. Selection by AICc. Fallback: ETS(A,N,N) -> prefix mean.

Engines
    ``statsmodels`` (default, exact grid) or ``statsforecast`` (much faster AutoARIMA/AutoETS
    with ``ic='aicc'``; its d is chosen by unit-root tests). The engine is recorded.

Every case records the model that actually produced the forecast (``fallback`` column), so
all-cases and primary-fit-only scores can both be computed (Section 3.3).
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from scipy import stats

from src.data.panel import Panel
from src.models.base import Forecaster, ForecastOutput, Q_LEVELS, Timer, apply_support

Z = stats.norm.ppf(Q_LEVELS)
LEVEL_FOR_TAU = {0.025: ("lo", 95), 0.05: ("lo", 90), 0.10: ("lo", 80), 0.25: ("lo", 50),
                 0.75: ("hi", 50), 0.90: ("hi", 80), 0.95: ("hi", 90), 0.975: ("hi", 95)}


def _gaussian_quantiles(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return mu[None, :] + sigma[None, :] * Z[:, None]  # (9, H)


def _clean(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    obs = np.flatnonzero(~np.isnan(y))
    if len(obs) == 0:
        return y[:0]
    y = y[obs[0]:]
    if np.isnan(y).any():  # interior gaps: carry last value forward (documented; filled releases have none)
        for k in range(1, len(y)):
            if np.isnan(y[k]):
                y[k] = y[k - 1]
    return y


# ======================================================================= ARIMA (statsmodels)
def _aicc(res) -> float:
    k = len(res.params)
    n = res.nobs
    if n - k - 1 <= 0:
        return np.inf
    return float(res.aic + 2 * k * (k + 1) / (n - k - 1))


def _kpss_d(y: np.ndarray, max_d: int = 2, alpha: float = 0.05) -> int:
    from statsmodels.tsa.stattools import kpss

    d, x = 0, y.copy()
    while d < max_d and len(x) > 10:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                _, p, _, _ = kpss(x, regression="c", nlags="auto")
            except Exception:  # noqa: BLE001
                break
        if p >= alpha:
            break
        x = np.diff(x)
        d += 1
    return d


def _fit_arima(y, order, maxiter):
    from statsmodels.tsa.arima.model import ARIMA

    trend = "c" if order[1] == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y, order=order, trend=trend, enforce_stationarity=True, enforce_invertibility=True).fit(
            method_kwargs={"maxiter": maxiter})
    retvals = getattr(res, "mle_retvals", None) or {}
    converged = bool(retvals.get("converged", True))
    admissible = True
    if order[0] > 0 and len(res.arroots):
        admissible &= bool(np.all(np.abs(res.arroots) > 1.0 + 1e-6))
    if order[2] > 0 and len(res.maroots):
        admissible &= bool(np.all(np.abs(res.maroots) > 1.0 + 1e-6))
    return res, converged, admissible


def arima_one(y: np.ndarray, horizon: int, p_max=3, d_max=2, q_max=3, d_selection="aicc", maxiter=200,
              min_obs: int = 8) -> dict[str, Any]:
    y = _clean(y)
    n = len(y)
    attempts = 0
    if n >= min_obs and np.nanstd(y) > 0:
        ds = range(d_max + 1) if d_selection == "aicc" else [_kpss_d(y, d_max)]
        best, best_ic, best_order = None, np.inf, None
        for d, p, q in itertools.product(ds, range(p_max + 1), range(q_max + 1)):
            if p + d + q + 2 >= n:
                continue
            attempts += 1
            try:
                res, conv, adm = _fit_arima(y, (p, d, q), maxiter)
            except Exception:  # noqa: BLE001 - a rejected candidate is not a forecast failure
                continue
            ic = _aicc(res)
            if conv and adm and np.isfinite(ic) and ic < best_ic:
                best, best_ic, best_order = res, ic, (p, d, q)
        if best is not None:
            fc = best.get_forecast(horizon)
            return {"mu": np.asarray(fc.predicted_mean, dtype=float), "sigma": np.sqrt(np.asarray(fc.var_pred_mean, dtype=float)),
                    "fallback": "none", "order": best_order, "aicc": best_ic, "attempts": attempts}
    for order, label in (((0, 1, 1), "arima_011"),):
        if n >= 4:
            try:
                res, conv, adm = _fit_arima(y, order, maxiter)
                if conv and adm:
                    fc = res.get_forecast(horizon)
                    return {"mu": np.asarray(fc.predicted_mean, dtype=float),
                            "sigma": np.sqrt(np.asarray(fc.var_pred_mean, dtype=float)),
                            "fallback": label, "order": order, "aicc": _aicc(res), "attempts": attempts}
            except Exception:  # noqa: BLE001
                pass
    if n >= 2:
        sd = float(np.std(np.diff(y), ddof=1)) if n > 2 else 0.0
        h = np.arange(1, horizon + 1)
        return {"mu": np.full(horizon, y[-1]), "sigma": sd * np.sqrt(h), "fallback": "arima_010_random_walk",
                "order": (0, 1, 0), "aicc": np.nan, "attempts": attempts}
    mean = float(np.nanmean(y)) if n else 0.0
    return {"mu": np.full(horizon, mean), "sigma": np.zeros(horizon), "fallback": "prefix_mean",
            "order": None, "aicc": np.nan, "attempts": attempts}


# ======================================================================= ETS (statsmodels)
def _ets_candidates(y: np.ndarray, m: int):
    positive = bool(np.all(y > 0))
    seasonal_ok = m > 1 and len(y) >= 2 * m + 2
    errors = ["add", "mul"] if positive else ["add"]
    trends = [(None, False), ("add", False), ("add", True)]
    seasons = [None]
    if seasonal_ok:
        seasons += ["add", "mul"] if positive else ["add"]
    for e, (t, damped), s in itertools.product(errors, trends, seasons):
        if e == "add" and s == "mul":
            continue  # unstable combination excluded, as in the forecast package
        yield e, t, damped, s


def ets_one(y: np.ndarray, horizon: int, season: int, n_sim: int = 1000, seed: int = 0, maxiter: int = 1000,
            min_obs: int = 6) -> dict[str, Any]:
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    y = _clean(y)
    n = len(y)
    attempts = 0
    best, best_ic, best_spec = None, np.inf, None
    if n >= min_obs and np.nanstd(y) > 0:
        for e, t, damped, s in _ets_candidates(y, season):
            attempts += 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ETSModel(y, error=e, trend=t, damped_trend=damped, seasonal=s,
                                     seasonal_periods=season if s else None, initialization_method="estimated")
                    res = model.fit(disp=False, maxiter=maxiter)
                ok = bool((getattr(res, "mle_retvals", None) or {}).get("converged", True))
                ic = float(res.aicc)
            except Exception:  # noqa: BLE001
                continue
            if ok and np.isfinite(ic) and ic < best_ic:
                best, best_ic, best_spec = res, ic, (e, t, damped, s)
    fallback = "none"
    if best is None and n >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best = ETSModel(y, error="add", trend=None, seasonal=None, initialization_method="estimated").fit(disp=False)
            best_spec, fallback = ("add", None, False, None), "ets_ann"
        except Exception:  # noqa: BLE001
            best = None
    if best is None:
        mean = float(np.mean(y)) if n else 0.0
        sd = float(np.std(y, ddof=1)) if n > 1 else 0.0
        return {"mu": np.full(horizon, mean), "sigma": np.full(horizon, sd), "samples": None,
                "fallback": "prefix_mean", "spec": None, "attempts": attempts}
    additive = best_spec[0] == "add" and best_spec[3] != "mul"
    if additive:
        pred = best.get_prediction(start=n, end=n + horizon - 1)
        mu = np.asarray(pred.predicted_mean, dtype=float)
        lo, hi = np.asarray(pred.pred_int(alpha=0.05), dtype=float).T
        sigma = (hi - lo) / (2 * stats.norm.ppf(0.975))
        return {"mu": mu, "sigma": sigma, "samples": None, "fallback": fallback, "spec": best_spec, "attempts": attempts}
    sims = best.simulate(nsimulations=horizon, repetitions=n_sim, anchor="end", random_state=seed)
    paths = np.asarray(sims, dtype=float).T  # (n_sim, H)
    return {"mu": paths.mean(axis=0), "sigma": paths.std(axis=0), "samples": paths, "fallback": fallback,
            "spec": best_spec, "attempts": attempts}


# ======================================================================= statsforecast engine
def _sf_one(kind: str, y: np.ndarray, horizon: int, season: int, cfg: dict) -> dict[str, Any]:
    from statsforecast.models import AutoARIMA, AutoETS

    y = _clean(y)
    levels = [50, 80, 90, 95]
    try:
        if len(y) < 8 or np.std(y) == 0:
            raise ValueError("insufficient or constant history")
        if kind == "arima":
            model = AutoARIMA(max_p=cfg.get("p_max", 3), max_q=cfg.get("q_max", 3), max_d=cfg.get("d_max", 2),
                              max_order=cfg.get("p_max", 3) + cfg.get("q_max", 3), seasonal=False, stepwise=False,
                              approximation=False, ic="aicc")
        else:
            model = AutoETS(season_length=season if len(y) >= 2 * season + 2 else 1, model="ZZZ")
        fc = model.forecast(y=y.astype(np.float64), h=horizon, level=levels)
        Q = np.vstack([fc[f"{side}-{lv}"] if tau != 0.5 else fc["mean"]
                       for tau, (side, lv) in [(t, LEVEL_FOR_TAU.get(t, ("mean", 0))) for t in Q_LEVELS]])
        mu = np.asarray(fc["mean"], dtype=float)
        sigma = (np.asarray(fc["hi-95"]) - np.asarray(fc["lo-95"])) / (2 * stats.norm.ppf(0.975))
        return {"mu": mu, "sigma": sigma, "Q": Q, "fallback": "none", "samples": None}
    except Exception as exc:  # noqa: BLE001
        n = len(y)
        mean = float(np.mean(y)) if n else 0.0
        if kind == "arima" and n >= 2:
            sd = float(np.std(np.diff(y), ddof=1)) if n > 2 else 0.0
            return {"mu": np.full(horizon, y[-1]), "sigma": sd * np.sqrt(np.arange(1, horizon + 1)),
                    "fallback": f"arima_010_random_walk ({type(exc).__name__})", "samples": None}
        return {"mu": np.full(horizon, mean), "sigma": np.full(horizon, float(np.std(y)) if n else 0.0),
                "fallback": f"prefix_mean ({type(exc).__name__})", "samples": None}


# ======================================================================= adapters
class _LocalStatModel(Forecaster):
    produces_quantiles = True
    kind = "arima"

    def __init__(self, engine: str = "statsmodels", n_jobs: int = 1, seed: int = 0, n_sim: int = 1000, **params):
        super().__init__(engine=engine, n_jobs=n_jobs, seed=seed, n_sim=n_sim, **params)
        self.engine, self.n_jobs, self.seed, self.n_sim = engine, int(n_jobs), int(seed), int(n_sim)
        self.revision = f"{engine}"

    def _one(self, y: np.ndarray, horizon: int, season: int) -> dict:
        if self.engine == "statsforecast":
            return _sf_one(self.kind, y, horizon, season, self.params)
        if self.kind == "arima":
            return arima_one(y, horizon, self.params.get("p_max", 3), self.params.get("d_max", 2),
                             self.params.get("q_max", 3), self.params.get("d_selection", "aicc"),
                             self.params.get("maxiter", 200))
        return ets_one(y, horizon, season, self.n_sim, self.seed, self.params.get("maxiter", 1000))

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        ctx = self.contexts(view)
        with Timer() as t:
            results = Parallel(n_jobs=self.n_jobs, prefer="processes", batch_size="auto")(
                delayed(self._one)(y, horizon, view.season) for y in ctx)
        n = len(ctx)
        mu = np.vstack([r["mu"] for r in results]).reshape(n, horizon)
        sigma = np.vstack([np.nan_to_num(r["sigma"]) for r in results]).reshape(n, horizon)
        Q = np.zeros((n, len(Q_LEVELS), horizon))
        samples_used = []
        for i, r in enumerate(results):
            if r.get("Q") is not None:
                Q[i] = r["Q"]
            elif r.get("samples") is not None:
                Q[i] = np.quantile(r["samples"], Q_LEVELS, axis=0)
                samples_used.append(i)
            else:
                Q[i] = _gaussian_quantiles(mu[i], sigma[i])
        Q = np.sort(Q, axis=1)
        point = mu.copy()
        point = apply_support(point, view.support)
        Qs = apply_support(Q, view.support)
        out = ForecastOutput(point=point, point_functional="mean", quantiles=Qs, quantiles_raw=Q,
                             fallback=[r["fallback"] for r in results], runtime_s=t.elapsed,
                             context_length=np.array([len(c) for c in ctx]), crps_method="parametric")
        out.meta["dist"] = {"kind": "normal", "mu": mu, "sigma": sigma, "floor_at_zero": view.support == "nonnegative",
                            "sample_rows": samples_used,
                            "samples": {i: results[i]["samples"] for i in samples_used}}
        out.meta["specs"] = [str(r.get("order") or r.get("spec")) for r in results]
        out.meta["attempts"] = [int(r.get("attempts", 0)) for r in results]
        return out


class ARIMAForecaster(_LocalStatModel):
    name = "arima"
    kind = "arima"


class ETSForecaster(_LocalStatModel):
    name = "ets"
    kind = "ets"
