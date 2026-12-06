"""Serving, refitting and resource benchmarks on a fixed workload (Table 5.10, Appendix G.2).

Workload definition (recorded with every measurement): dataset, horizon, effective context,
batch size, number of paths, numeric precision, threads, warm-up iterations, repetitions.

Measured quantities
* cold load: model construction from local files (optionally in a fresh subprocess)
* warm inference: per-batch latency over ``repetitions`` timed batches after ``warmup``
  untimed batches; amortised per-series time = batch time / batch size; p50 and p95
* nominal throughput = 1 / amortised median (labelled as derived, not a separate measurement)
* peak RSS, peak VRAM (allocator), mean CPU and GPU utilisation
* LightGBM: feature preparation and fitting seconds per full refit, prediction per series
* ARIMA/ETS: fit-and-forecast seconds per series (local models refit at every issue)
* parameter counts, checkpoint sizes, forecast failures
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarking.monitors import ResourceMonitor, TimedRegion, directory_bytes
from src.experiments import common
from src.models.registry import build_model, model_config
from src.utilities.config import get_dotted
from src.utilities.hardware import environment_snapshot
from src.utilities.io import write_json, write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("benchmarking.serving")


def _workload_view(cfg: dict, wl: dict):
    panel = common.panel(cfg, wl["dataset"], "profile")
    rng = np.random.default_rng(int(wl.get("seed", 20261204)))
    n = min(int(wl["n_series"]), panel.n_series)
    idx = np.sort(rng.choice(panel.n_series, size=n, replace=False))
    t = int(wl["origin"])
    return panel, panel.history_view(idx, np.full(n, t))


def _summ(lat_batch_s: list[float], batch: int) -> dict:
    a = np.array(lat_batch_s)
    per = a / batch * 1000.0
    return {"p50_batch_ms": float(np.median(a) * 1000), "p95_batch_ms": float(np.percentile(a, 95) * 1000),
            "p50_ms_per_series": float(np.median(per)), "p95_ms_per_series": float(np.percentile(per, 95)),
            "throughput_series_per_s_derived": float(1000.0 / np.median(per)) if np.median(per) > 0 else np.nan,
            "repetitions": len(a)}


def cold_load_subprocess(cfg_path: str, model_name: str, dataset: str) -> float:
    """Time model loading in a fresh interpreter (cold process, warm file cache)."""
    code = (
        "import sys, json, time; sys.path.insert(0, %r);"
        "from src.utilities.config import load_config; from src.models.registry import build_model;"
        "cfg = load_config(%r); m = build_model(cfg, %r, %r); t = m.load(); print(json.dumps({'load': t}))"
    ) % (str(Path(__file__).resolve().parents[2]), cfg_path, model_name, dataset)
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return float(json.loads(out.strip().splitlines()[-1])["load"])


def bench_sampled_model(cfg: dict, name: str, wl: dict, batch: int) -> dict:
    panel, view = _workload_view(cfg, wl)
    H = int(wl["horizon"])
    model = build_model(cfg, name, wl["dataset"], {"batch_size": batch})
    fam = model_config(cfg, name, wl["dataset"])["family"]
    cold = np.nan
    if fam == "chronos":
        cold = cold_load_subprocess(cfg["_meta"]["config_path"], name, wl["dataset"]) if wl.get("cold_in_subprocess") else model.load()
        if model.pipeline is None:
            model.load()
        ctx = model.contexts(view, max_len=model.context_length)
        call = lambda b: model.predict_samples(b, H, 0)  # noqa: E731
        gpu = model.device.startswith("cuda")
    else:  # lag_llama
        c = model.capped_context(view.freq, wl.get("context_length"))
        with TimedRegion() as tl:
            model._predictor(c, H)
        cold = tl.elapsed
        ctx = model.contexts(view)
        def call(b):  # noqa: E306
            sub = view.subset(np.arange(len(b)))
            return model.forecast_with_context(sub, H, c)
        gpu = True
    batches = [ctx[i: i + batch] for i in range(0, len(ctx) - batch + 1, batch)] or [ctx[:batch]]
    warm, reps = int(wl.get("warmup", 3)), int(wl.get("repetitions", 20))
    failures = 0
    for k in range(warm):
        call(batches[k % len(batches)])
    lat = []
    with ResourceMonitor() as mon:
        for k in range(reps):
            try:
                with TimedRegion(gpu=gpu) as tr:
                    call(batches[k % len(batches)])
                lat.append(tr.elapsed)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                log.error("benchmark failure %s: %s", name, exc)
    res = {"model": name, "tier": "gpu" if gpu else "cpu", "batch_size": batch, "cold_load_seconds": cold,
           "failures": failures, **_summ(lat, batch), **mon.summary()}
    try:
        res["param_count"] = model.parameter_count() if fam == "chronos" else model.parameter_count(H, c)
    except Exception:  # noqa: BLE001
        res["param_count"] = np.nan
    if fam == "chronos":
        try:
            from huggingface_hub import scan_cache_dir

            info = scan_cache_dir()
            res["checkpoint_bytes"] = sum(r.size_on_disk for r in info.repos if r.repo_id == model.checkpoint)
        except Exception:  # noqa: BLE001
            res["checkpoint_bytes"] = np.nan
    else:
        res["checkpoint_bytes"] = Path(model.ckpt_path).stat().st_size if Path(model.ckpt_path).exists() else np.nan
    return res


def bench_lightgbm(cfg: dict, name: str, wl: dict) -> dict:
    from src.features.direct import DesignBuilder

    panel = common.panel(cfg, wl["dataset"], "benchmark")
    H, t = int(wl["horizon"]), int(wl["origin"])
    view = panel.history_view(np.arange(panel.n_series), np.full(panel.n_series, t))
    model = build_model(cfg, name, wl["dataset"])
    with ResourceMonitor() as mon:
        info = model.fit(view, H)
        builder = DesignBuilder(view, model.spec)
        lat = []
        for k in range(int(wl.get("repetitions", 20))):
            rows = np.arange(min(int(wl.get("predict_batch", 1024)), panel.n_series))
            with TimedRegion() as tr:
                X, _, scale = builder.rows(rows, np.full(len(rows), t), H, with_label=False)
                for b in model.boosters.values():
                    b.predict(X)
            lat.append(tr.elapsed)
    tmp = Path(cfg["paths"]["benchmarks"]) / f"_{name}_boosters"
    model.save_boosters(tmp)
    with TimedRegion() as tl:
        model.load_boosters(tmp)
    n_leaves = sum(b.num_trees() for b in model.boosters.values())
    return {"model": name, "tier": "cpu", "batch_size": int(wl.get("predict_batch", 1024)), "cold_load_seconds": tl.elapsed,
            "feature_seconds_per_refit": info["feature_seconds"], "fit_seconds_per_refit": info["fit_seconds"],
            "train_rows": info["train_rows"], "failures": 0, "param_count": n_leaves,
            "checkpoint_bytes": directory_bytes(tmp), **_summ(lat, int(wl.get("predict_batch", 1024))), **mon.summary()}


def bench_local(cfg: dict, name: str, wl: dict) -> dict:
    panel, view = _workload_view(cfg, {**wl, "n_series": wl.get("local_n_series", 200)})
    model = build_model(cfg, name, wl["dataset"], {"n_jobs": 1})
    H = int(wl["horizon"])
    lat = []
    with ResourceMonitor() as mon:
        for i in range(view.n_series):
            sub = view.subset(np.array([i]))
            with TimedRegion() as tr:
                out = model.forecast(sub, H)
            lat.append(tr.elapsed)
    return {"model": name, "tier": "cpu", "batch_size": 1, "cold_load_seconds": 0.0, "failures": 0,
            "param_count": np.nan, "checkpoint_bytes": 0, **_summ(lat, 1), **mon.summary()}


def run(cfg: dict, models: list[str] | None = None) -> pd.DataFrame:
    bc = get_dotted(cfg, "benchmarking")
    wl = bc["workload"]
    rows = []
    names = models or bc["models"]
    if not models and get_dotted(cfg, "experiment.exclude_lagllama", False):
        names = [n for n in names if model_config(cfg, n, wl["dataset"])["family"] != "lag_llama"]
    for name in names:
        fam = model_config(cfg, name, wl["dataset"])["family"]
        log.info("Benchmarking %s (%s)", name, fam)
        try:
            if fam in ("chronos", "lag_llama"):
                for b in bc.get("batch_sizes", [64]):
                    rows.append({**bench_sampled_model(cfg, name, wl, int(b)), **{f"workload_{k}": v for k, v in wl.items()}})
            elif fam == "lightgbm":
                rows.append({**bench_lightgbm(cfg, name, wl), **{f"workload_{k}": v for k, v in wl.items()}})
            elif fam in ("arima", "ets"):
                rows.append({**bench_local(cfg, name, wl), **{f"workload_{k}": v for k, v in wl.items()}})
        except Exception as exc:  # noqa: BLE001
            log.error("Benchmark of %s failed: %s", name, exc)
            rows.append({"model": name, "failures": 1, "error": repr(exc)})
    raw = pd.DataFrame(rows)
    out = Path(cfg["paths"]["benchmarks"])
    prior = out / "serving_raw.parquet"
    if prior.exists():  # merge with runs from the other environment (e.g. Lag-Llama)
        old = pd.read_parquet(prior)
        raw = pd.concat([old[~old["model"].isin(raw["model"])], raw], ignore_index=True)
    write_parquet(raw, out / "serving_raw.parquet")
    ref_batch = int(bc.get("reference_batch", 64))
    summ = raw[(raw.get("batch_size", ref_batch) == ref_batch) | ~raw["model"].str.startswith(("chronos", "lag_llama"))]
    write_parquet(summ, out / "serving_summary.parquet")
    write_json(environment_snapshot(str(Path(__file__).resolve().parents[2])), out / "environment.json")
    return raw
