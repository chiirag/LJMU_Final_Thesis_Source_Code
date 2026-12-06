"""Appendix C analytical and simulated scenarios - kept separate from empirical benchmarks.

C.1 context length after a permanent mean shift (analytical; innovation variance 9, shift 4)
C.2 Gaussian calibration scenarios (simulation: 4,096 standard-normal outcomes, 100 common
    standard-normal innovations per outcome, NumPy default generator seed 20261204) and the
    exact population coverage 2 Phi(s Phi^-1((1+p)/2)) - 1
C.2 controlled information-access simulation (20,000 rows, seed 20261205; known coefficients;
    conditional-mean predictors, not fitted trees)
C.3 batch-size / memory scenario and workload growth (stated models, not hardware laws)
D.2 CRPS worked example (samples 0 and 2, observation 1 -> 0.5)

Every output carries ``evidence_type`` = analytical | simulation so it is never confused with
an empirical benchmark result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.probabilistic import CENTRAL_ALPHAS, crps_normal, crps_samples, wis
from src.experiments import common
from src.utilities.config import get_dotted
from src.utilities.forecast_store import QUANTILE_LEVELS
from src.utilities.io import write_parquet


# ---------------------------------------------------------------- C.1
def context_shift_curves(sigma2: float = 9.0, shift: float = 4.0, contexts=range(1, 257), post_break=(1, 2, 4, 8, 16)) -> pd.DataFrame:
    rows = []
    for k in post_break:
        for c in contexts:
            bias = -shift * max(c - k, 0) / c
            rows.append({"post_break_obs": k, "context": c, "bias": bias,
                         "mse_shift": sigma2 * (1 + 1 / c) + bias ** 2, "mse_stable": sigma2 * (1 + 1 / c)})
    return pd.DataFrame(rows).assign(evidence_type="analytical")


# ---------------------------------------------------------------- C.2 Gaussian calibration
def gaussian_scenarios(n_obs: int = 4096, n_paths: int = 100, seed: int = 20261204,
                       scenarios=((0.7, 0.0), (1.0, 0.0), (1.5, 0.0), (1.0, 0.5))) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n_obs)                 # draw order: outcomes first ...
    z = rng.standard_normal((n_obs, n_paths))      # ... then common innovations
    levels = np.array(QUANTILE_LEVELS)
    rows = []
    for sd, shift in scenarios:
        samples = shift + sd * z
        Q = shift + sd * stats.norm.ppf(levels)[None, :].repeat(n_obs, axis=0)
        cov = {}
        for a in (0.20, 0.05):
            lo, hi = shift + sd * stats.norm.ppf(a / 2), shift + sd * stats.norm.ppf(1 - a / 2)
            cov[int(round(100 * (1 - a)))] = float(np.mean((y >= lo) & (y <= hi)) * 100)
        rows.append({"sd": sd, "mean_shift": shift,
                     "sample_crps": float(crps_samples(y, samples).mean()),
                     "sample_crps_fair": float(crps_samples(y, samples, fair=True).mean()),
                     "normal_crps": float(crps_normal(y, np.full(n_obs, shift), np.full(n_obs, sd)).mean()),
                     "wis": float(wis(y, Q).mean()), "cov_80": cov[80], "cov_95": cov[95]})
    return pd.DataFrame(rows).assign(evidence_type="simulation", n_obs=n_obs, n_paths=n_paths, seed=seed)


def population_coverage(sds=(0.7, 1.0, 1.5), nominal=np.linspace(0.01, 0.99, 99)) -> pd.DataFrame:
    rows = []
    for s in sds:
        for p in nominal:
            rows.append({"sd": s, "nominal": p, "coverage": 2 * stats.norm.cdf(s * stats.norm.ppf((1 + p) / 2)) - 1})
    return pd.DataFrame(rows).assign(evidence_type="analytical")


# ---------------------------------------------------------------- C.2 information access
def information_access_simulation(n: int = 20000, seed: int = 20261205, base: float = 18.0, weekend: float = 3.0,
                                  price_effect: float = 6.0, event_effect: float = 4.0, noise_sd: float = 3.0,
                                  p_price: float = 0.18, p_event: float = 0.08, p_known: float = 0.60) -> pd.DataFrame:
    """Draw order: weekday, price event, special event, announcement, noise (documented)."""
    rng = np.random.default_rng(seed)
    wday = rng.integers(0, 7, size=n)
    price = rng.random(n) < p_price
    event = rng.random(n) < p_event
    known = rng.random(n) < p_known
    eps = rng.normal(0.0, noise_sd, size=n)
    wk = (wday >= 5).astype(float)
    y = base + weekend * wk + price_effect * price + event_effect * event + eps
    e_wk = 2.0 / 7.0
    preds = {
        "Target only": base + weekend * e_wk + price_effect * p_price + event_effect * p_event,
        "Calendar": base + weekend * wk + price_effect * p_price + event_effect * p_event,
        "Admissible price": base + weekend * wk + price_effect * np.where(known, price, p_price) + event_effect * p_event,
        "Full admissible": base + weekend * wk + price_effect * np.where(known, price, p_price) + event_effect * event,
        "Retrospective price": base + weekend * wk + price_effect * price + event_effect * event,
    }
    rows = []
    for k, f in preds.items():
        f = np.broadcast_to(f, y.shape)
        rows.append({"information": k, "mae": float(np.mean(np.abs(y - f))), "rmse": float(np.sqrt(np.mean((y - f) ** 2))),
                     "bias": float(np.mean(f - y)), "admissible": k != "Retrospective price"})
    return pd.DataFrame(rows).assign(evidence_type="simulation", n=n, seed=seed)


# ---------------------------------------------------------------- C.3 batch and growth
def batch_scenario(ref_batch: int = 64, fixed_gb: float = 2.2, ref_peak_gb: float = 8.6, ref_ms: float = 4.85,
                   batches=(1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512), device_gb: float = 48.0) -> pd.DataFrame:
    per_series_gb = (ref_peak_gb - fixed_gb) / ref_batch
    rows = []
    for b in batches:
        mem = fixed_gb + per_series_gb * b
        ms = ref_ms * (0.5 + 0.5 * ref_batch / b)
        rows.append({"batch": b, "memory_gb": mem, "ms_per_series": ms, "fits_device": mem <= device_gb})
    return pd.DataFrame(rows).assign(evidence_type="analytical", device_gb=device_gb)


def crps_worked_example() -> pd.DataFrame:
    v = float(crps_samples(np.array([1.0]), np.array([[0.0, 2.0]]))[0])
    point = float(crps_samples(np.array([1.0]), np.array([[3.0, 3.0, 3.0]]))[0])
    Q = np.full((1, 9), 3.0)
    return pd.DataFrame([{"example": "samples {0,2}, y=1", "crps": v, "expected": 0.5},
                         {"example": "point mass 3, y=1", "crps": point, "wis": float(wis(np.array([1.0]), Q)[0]), "expected": 2.0}]
                        ).assign(evidence_type="analytical")


def _batch_kwargs(cfg: dict, sc: dict) -> dict:
    """Anchor the C.3 scenario on measured Chronos-small serving data when available."""
    from pathlib import Path

    b = dict(sc.get("batch") or {})
    source = b.pop("anchor_source", "measured")
    model = b.pop("anchor_model", "chronos_small")
    if "batches" in b:
        b["batches"] = tuple(b["batches"])
    path = Path(cfg["paths"]["benchmarks"]) / "serving_summary.parquet"
    if source == "measured" and path.exists():
        bench = pd.read_parquet(path)
        row = bench[(bench["model"] == model)]
        if "batch_size" in row:
            row = row[row["batch_size"] == b.get("ref_batch", 64)]
        if len(row):
            b["ref_ms"] = float(row["p50_ms_per_series"].iloc[0])
            if "peak_vram_gb" in row and np.isfinite(row["peak_vram_gb"].iloc[0]):
                b["ref_peak_gb"] = float(row["peak_vram_gb"].iloc[0])
    return b


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    sc = get_dotted(cfg, "supplementary") or {}
    out = {
        "figure_C_1": context_shift_curves(**(sc.get("context_shift") or {})),
        "table_C_1": gaussian_scenarios(**{k: (tuple(map(tuple, v)) if k == "scenarios" else v)
                                           for k, v in (sc.get("gaussian") or {}).items()}),
        "figure_C_2": population_coverage(),
        "table_C_2": information_access_simulation(**(sc.get("information_access") or {})),
        "figure_C_3": batch_scenario(**_batch_kwargs(cfg, sc)),
        "crps_example": crps_worked_example(),
    }
    mdir = common.metrics_dir(cfg) / "supplementary"
    for k, df in out.items():
        write_parquet(df, mdir / f"{k}.parquet")
    return out
