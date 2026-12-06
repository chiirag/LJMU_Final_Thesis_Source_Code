"""Leakage-free rolling-origin runner shared by every model and experiment.

For each model and task group (an origin, or an age-aligned origin slot):

1. build a *history view* in which every value after each row's origin is NaN;
2. call the model adapter on that view only;
3. attach realised targets, observed-target masks and prefix-only scales;
4. compute cell-level CRPS from samples, a parametric distribution or the exact empirical
   distribution (never from WIS);
5. write the partition atomically; completed partitions are skipped on resume.

Forecast failures are retained: the configured fallback model forecasts the failed cases and
the records name the fallback, so portfolio-wide scores include what would have been issued.
"""
from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data.panel import Panel
from src.evaluation.origins import OriginDesign
from src.evaluation.probabilistic import crps_samples
from src.evaluation.scaling import compute_task_scales
from src.models.base import Forecaster, ForecastOutput
from src.models.registry import build_model
from src.utilities.config import get_dotted
from src.utilities.forecast_store import QUANTILE_COLUMNS, ForecastStore, PartitionKey
from src.utilities.logging_utils import EventLog, get_logger
from src.utilities.seeds import derive_seed

log = get_logger("evaluation.backtest")


# ---------------------------------------------------------------------- CRPS helpers
def _crps_parametric(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, floor: bool, n_grid: int = 400,
                     chunk: int = 20000) -> np.ndarray:
    """CRPS of N(mu, sigma) (optionally floored at zero) via deterministic quantile-grid draws."""
    out = np.full(len(y), np.nan)
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sigma)
    idx = np.flatnonzero(ok)
    z = stats.norm.ppf((np.arange(1, n_grid + 1) - 0.5) / n_grid)
    for a in range(0, len(idx), chunk):
        sel = idx[a: a + chunk]
        draws = mu[sel, None] + np.maximum(sigma[sel], 0.0)[:, None] * z[None, :]
        if floor:
            draws = np.maximum(draws, 0.0)
        out[sel] = crps_samples(y[sel], draws)
    return out


def _crps_empirical_rows(prefixes: list[np.ndarray], Ytrue: np.ndarray) -> np.ndarray:
    n, h = Ytrue.shape
    out = np.full((n, h), np.nan)
    for i, x in enumerate(prefixes):
        x = np.sort(np.asarray(x, dtype=np.float64))
        m = len(x)
        if m == 0:
            continue
        j = np.arange(1, m + 1)
        half = (x * (2 * j - m - 1)).sum() / (m * m)
        yi = Ytrue[i]
        ok = np.isfinite(yi)
        out[i, ok] = np.abs(x[None, :] - yi[ok, None]).mean(axis=1) - half
    return out


def cell_crps(out: ForecastOutput, Ytrue: np.ndarray) -> tuple[np.ndarray, str]:
    n, h = Ytrue.shape
    if out.samples is not None:
        S = out.samples
        flat = np.transpose(S, (0, 2, 1)).reshape(n * h, S.shape[1])
        y = Ytrue.reshape(-1)
        res = np.full(n * h, np.nan)
        ok = np.isfinite(y)
        res[ok] = crps_samples(y[ok], flat[ok])
        return res.reshape(n, h), "samples_nrg"
    if "empirical_support" in out.meta:
        return _crps_empirical_rows(out.meta["empirical_support"], Ytrue), "exact_empirical"
    dist = out.meta.get("dist")
    if dist and dist.get("kind") == "normal":
        res = _crps_parametric(Ytrue.reshape(-1), dist["mu"].reshape(-1), dist["sigma"].reshape(-1),
                               bool(dist.get("floor_at_zero"))).reshape(n, h)
        for i, paths in (dist.get("samples") or {}).items():
            if paths is not None:
                p = np.maximum(paths, 0.0) if dist.get("floor_at_zero") else paths
                ok = np.isfinite(Ytrue[i])
                res[i, ok] = crps_samples(Ytrue[i, ok], p.T[ok])
        return res, "parametric_normal" + ("_floored" if dist.get("floor_at_zero") else "")
    return np.full((n, h), np.nan), "unavailable_quantiles_only"


# ---------------------------------------------------------------------- record assembly
def assemble_records(panel: Panel, tasks: pd.DataFrame, out: ForecastOutput, horizon: int, model: Forecaster,
                     scales: pd.DataFrame, cfg_extra: dict) -> pd.DataFrame:
    n = len(tasks)
    idx = tasks["series_idx"].to_numpy()
    t = tasks["origin_time"].to_numpy(dtype=int)
    leads = np.arange(1, horizon + 1)
    cols = t[:, None] + leads[None, :] - 1
    inside = cols < panel.T
    Ytrue = np.full((n, horizon), np.nan)
    Ytrue[inside] = panel.Y[np.repeat(idx, horizon).reshape(n, horizon)[inside], cols[inside]]
    lengths = panel.lengths[idx][:, None]
    Ytrue[cols >= lengths] = np.nan
    obs = panel.observed_mask()
    Yobs = np.zeros((n, horizon), dtype=bool)
    Yobs[inside] = obs[np.repeat(idx, horizon).reshape(n, horizon)[inside], cols[inside]]
    Yobs &= cols < lengths
    crps, crps_method = cell_crps(out, Ytrue)
    rec = pd.DataFrame({
        "dataset": panel.name,
        "series_id": np.repeat(tasks["series_id"].to_numpy(), horizon),
        "model": model.name,
        "model_revision": str(out.meta.get("resolved_revision") or model.revision),
        "origin_id": np.repeat(tasks["task_group"].to_numpy(), horizon),
        "origin_time": np.repeat(t, horizon),
        "forecast_horizon": horizon,
        "lead": np.tile(leads, n),
        "target_time": (t[:, None] + leads[None, :]).reshape(-1),
        "y_true": Ytrue.reshape(-1),
        "y_observed": Yobs.reshape(-1),
        "point": out.point.reshape(-1),
        "point_functional": out.point_functional,
        "crps_cell": crps.reshape(-1),
        "crps_method": crps_method,
        "n_samples": out.samples.shape[1] if out.samples is not None else 0,
        "context_length": np.repeat(np.asarray(out.context_length), horizon),
        "feature_arm": cfg_extra.get("feature_arm", "n/a"),
        "refit_policy": cfg_extra.get("refit_policy", "n/a"),
        "seed": cfg_extra.get("seed", -1),
        "fallback": np.repeat(np.asarray(out.fallback, dtype=object), horizon),
        "runtime_s": out.runtime_s / max(n, 1),
        "sample_row": np.repeat(np.arange(n), horizon) if out.samples is not None else -1,
    })
    if out.quantiles is not None:
        Q = np.transpose(out.quantiles, (0, 2, 1)).reshape(n * horizon, -1)
        for k, c in enumerate(QUANTILE_COLUMNS):
            rec[c] = Q[:, k]
        if out.quantiles_raw is not None:
            R = np.transpose(out.quantiles_raw, (0, 2, 1)).reshape(n * horizon, -1)
            if not np.allclose(R, Q, equal_nan=True):
                for k, c in enumerate(QUANTILE_COLUMNS):
                    rec[c.replace("q_", "qraw_")] = R[:, k]
    else:
        for c in QUANTILE_COLUMNS:
            rec[c] = np.nan
    sc = scales.set_index(["series_id", "origin_id"])
    key = pd.MultiIndex.from_arrays([rec["series_id"], rec["origin_id"]])
    for c in ("scale_mase", "scale_rmsse", "mase_eligible", "rmsse_eligible"):
        rec[c] = sc[c].reindex(key).to_numpy()
    return rec


def _cache_key(cfg: dict, model: Forecaster, dataset: str, tasks: pd.DataFrame, horizon: int, extra: dict) -> str:
    """Depends on the *effective* model parameters (including tuned overrides), the cases and the horizon."""
    payload = {
        "model": model.describe(), "dataset": dataset, "horizon": horizon,
        "series": hashlib.sha256("|".join(tasks["series_id"].astype(str)).encode()).hexdigest(),
        "times": hashlib.sha256(tasks["origin_time"].to_numpy().tobytes()).hexdigest(), **extra,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]


# ---------------------------------------------------------------------- runner
def run_model(cfg: dict, panel: Panel, design: OriginDesign, model_name: str, store: ForecastStore,
              purposes: tuple[str, ...] = ("test",), resume: bool = True, model: Forecaster | None = None,
              extra: dict | None = None, event_log: EventLog | None = None, store_samples: bool | None = None) -> list[Path]:
    extra = dict(extra or {})
    model = model or build_model(cfg, model_name, panel.name)
    if store_samples is None:
        store_samples = bool(get_dotted(cfg, f"storage.store_samples.{panel.name}", True))
    fallback_name = get_dotted(cfg, "evaluation.failure_fallback_model", "seasonal_naive")
    mask = design.tasks["purpose"].apply(lambda p: any(x in p.split(",") for x in purposes))
    tasks_all = design.tasks[mask]
    written = []
    refit_policy = getattr(model, "refit_policy", "n/a")
    for g, tasks in sorted(tasks_all.groupby("task_group"), key=lambda kv: int(kv[1]["origin_time"].min())):
        tasks = tasks.sort_values("series_idx").reset_index(drop=True)
        horizon = int(tasks["h_max"].max())
        key = PartitionKey(panel.name, model.name, int(g), store.experiment)
        ck = _cache_key(cfg, model, panel.name, tasks, horizon, extra)
        if resume and store.is_complete(key, ck):
            log.info("[resume] %s %s origin=%s complete", panel.name, model.name, g)
            if hasattr(model, "n_calls"):
                model.n_calls += 1
            if hasattr(model, "load_boosters") and not getattr(model, "boosters", None):
                model.load_boosters(store.model_dir(panel.name, model.name) / "boosters")
            continue
        view = panel.history_view(tasks["series_idx"].to_numpy(), tasks["origin_time"].to_numpy())
        try:
            out = model.forecast(view, horizon)
        except Exception as exc:  # noqa: BLE001 - failures are recorded, not dropped
            log.error("%s failed on %s origin %s: %s", model.name, panel.name, g, exc)
            if event_log:
                event_log.write("forecast_failure", model=model.name, dataset=panel.name, origin_id=int(g),
                                error=repr(exc), traceback=traceback.format_exc())
            if not fallback_name:
                raise
            fb_model = build_model(cfg, fallback_name, panel.name)
            out = fb_model.forecast(view, horizon)
            out.fallback = [f"model_failure->{fallback_name}"] * len(tasks)
        scales = compute_task_scales(panel, tasks, get_dotted(cfg, f"evaluation.scales.{panel.name}.mase_start", "first_observation"),
                                     get_dotted(cfg, f"evaluation.scales.{panel.name}.rmsse_start", "first_nonzero"),
                                     get_dotted(cfg, f"evaluation.scales.{panel.name}.short_history", "exclude"))
        rec = assemble_records(panel, tasks, out, horizon, model, scales,
                               {**extra, "refit_policy": refit_policy,
                                "seed": derive_seed(int(get_dotted(cfg, "experiment.seed", 0)), model.name, int(g))})
        summary = pd.Series(out.fallback).value_counts().to_dict()
        if event_log:
            event_log.write("partition_done", model=model.name, dataset=panel.name, origin_id=int(g), rows=len(rec),
                            fallbacks=summary, runtime_s=out.runtime_s,
                            fit_info=out.meta.get("fit_info"), oom_events=out.meta.get("oom_events"))
        store.write_partition(key, rec, ck,
                              samples=out.samples if (store_samples and out.samples is not None) else None,
                              sample_series_ids=tasks["series_id"].to_numpy(),
                              raw_samples=out.raw_samples if store_samples else None,
                              extra={"fallbacks": summary, "runtime_s": out.runtime_s})
        if hasattr(model, "save_boosters") and out.meta.get("refit"):
            model.save_boosters(store.model_dir(panel.name, model.name) / "boosters")
        written.append(store.record_path(key))
        log.info("%s %s origin=%s: %d rows, %.1fs", panel.name, model.name, g, len(rec), out.runtime_s)
    return written
