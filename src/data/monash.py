"""Monash archive loaders: Dominick weekly profit and Car Parts monthly units."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.panel import Panel, from_ragged
from src.data.tsf import read_tsf
from src.utilities.logging_utils import get_logger

log = get_logger("data.monash")

CAR_PARTS_START = pd.Timestamp("1998-01-01")
CAR_PARTS_LENGTH = 51


def _find(raw_dir: Path, sub: str, filename: str) -> Path:
    for cand in (raw_dir / sub / filename, raw_dir / filename):
        if cand.exists():
            return cand
    nested = sorted((raw_dir / sub).rglob(filename)) if (raw_dir / sub).exists() else []
    if nested:
        return nested[0]
    raise FileNotFoundError(f"{filename} not found under {raw_dir}/{sub}; run scripts/download_datasets.py")


# ---------------------------------------------------------------------- Dominick
def build_dominick_panel(raw_dir: str | Path) -> Panel:
    """Full Dominick archive (approximately 115,704 weekly signed-profit series).

    The TSF file carries no calendar start per SKU, so histories are aligned by series age:
    column 0 is each series' first recorded week.
    """
    tsf = read_tsf(_find(Path(raw_dir), "dominick", "dominick_dataset.tsf"))
    Y, lengths = from_ragged(tsf.values)
    ids = np.array(tsf.ids(), dtype=str)
    meta = pd.DataFrame({"series_id": ids, "archive_row": np.arange(len(ids)), "length": lengths})
    return Panel(
        name="dominick", freq="W", season=52, support="real", ids=ids, Y=Y, lengths=lengths,
        observed=None, meta=meta, calendar=None, prices=None,
        extras={"alignment": "series_age", "tsf_frequency": tsf.frequency},
    )


def stratified_sample(
    panel: Panel,
    n: int,
    seed: int,
    n_length_bins: int = 5,
    n_volatility_bins: int = 5,
    volatility_fraction: float = 0.5,
) -> np.ndarray:
    """Deterministic stratified sample of up to ``n`` series (proposal Section 7.2).

    Strata cross quantile bins of history length and of a volatility statistic computed on
    the first ``volatility_fraction`` of each history only, so no evaluation window informs
    the selection. Allocation is proportional with largest-remainder rounding.
    """
    if n >= panel.n_series:
        return np.arange(panel.n_series)
    vols = np.empty(panel.n_series)
    for i in range(panel.n_series):
        L = int(panel.lengths[i])
        x = panel.Y[i, : max(2, int(np.floor(L * volatility_fraction)))]
        x = x[~np.isnan(x)]
        scale = np.mean(np.abs(x)) if len(x) else 0.0
        vols[i] = (np.std(x) / scale) if scale > 0 else 0.0
    lbin = pd.qcut(panel.lengths, q=n_length_bins, labels=False, duplicates="drop")
    vbin = pd.qcut(vols, q=n_volatility_bins, labels=False, duplicates="drop")
    strata = np.asarray(lbin) * 100 + np.asarray(vbin)
    keys, counts = np.unique(strata, return_counts=True)
    raw_alloc = counts / counts.sum() * n
    alloc = np.floor(raw_alloc).astype(int)
    remainder = n - alloc.sum()
    order = np.argsort(-(raw_alloc - alloc), kind="stable")
    alloc[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for key, k in zip(keys, alloc):
        rows = np.flatnonzero(strata == key)
        k = min(k, len(rows))
        if k > 0:
            chosen.append(rng.choice(rows, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


def persistent_sample_ids(panel: Panel, path: str | Path, n: int, seed: int, **kwargs) -> np.ndarray:
    """Load a persisted sample (by series identifier) or draw and persist a new one."""
    path = Path(path)
    if path.exists():
        ids = pd.read_csv(path)["series_id"].astype(str).to_numpy()
        pos = {s: i for i, s in enumerate(panel.ids)}
        missing = [s for s in ids if s not in pos]
        if missing:
            raise ValueError(f"{len(missing)} persisted Dominick identifiers absent from the archive")
        log.info("Reusing persisted Dominick benchmark sample (%d series) from %s", len(ids), path)
        return np.array([pos[s] for s in ids])
    idx = stratified_sample(panel, n=n, seed=seed, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"series_id": panel.ids[idx], "archive_row": idx, "length": panel.lengths[idx]}).to_csv(path, index=False)
    log.info("Drew and persisted Dominick benchmark sample (%d series) to %s", len(idx), path)
    return idx


# ---------------------------------------------------------------------- Car Parts
def build_car_parts_panel(raw_dir: str | Path) -> Panel:
    """Car Parts filled release with the original-gap release as an observed-target mask."""
    raw_dir = Path(raw_dir)
    filled = read_tsf(_find(raw_dir, "car_parts", "car_parts_dataset_without_missing_values.tsf"))
    original = read_tsf(_find(raw_dir, "car_parts", "car_parts_dataset_with_missing_values.tsf"))
    f_ids, o_ids = filled.ids(), original.ids()
    if f_ids != o_ids:
        o_pos = {s: i for i, s in enumerate(o_ids)}
        if set(f_ids) != set(o_ids):
            raise ValueError("Car Parts releases do not share the same series identifiers")
        orig_values = [original.values[o_pos[s]] for s in f_ids]
    else:
        orig_values = original.values
    Yf, lf = from_ragged(filled.values)
    Yo, lo = from_ragged(orig_values)
    if Yf.shape != Yo.shape:
        raise ValueError(f"Car Parts releases have different shapes {Yf.shape} vs {Yo.shape}")
    observed = ~np.isnan(Yo)
    starts = [a.get("start_timestamp") for a in filled.series_attrs]
    start = pd.Timestamp(starts[0]) if starts and starts[0] is not None else CAR_PARTS_START
    dates = pd.date_range(start, periods=Yf.shape[1], freq="MS")
    calendar = pd.DataFrame({"month_index": np.arange(1, Yf.shape[1] + 1), "date": dates, "month": dates.month})
    ids = np.array(f_ids, dtype=str)
    meta = pd.DataFrame({"series_id": ids, "archive_row": np.arange(len(ids)),
                         "n_missing_original": (~observed).sum(axis=1)})
    return Panel(
        name="car_parts", freq="M", season=12, support="nonnegative", ids=ids, Y=Yf, lengths=lf,
        observed=observed, meta=meta, calendar=calendar, prices=None,
        extras={"original_release_Y_available": True},
    )


def car_parts_original_matrix(raw_dir: str | Path, ids: np.ndarray) -> np.ndarray:
    """Original-gap release aligned to ``ids`` (used by EDA and alignment checks)."""
    original = read_tsf(_find(Path(raw_dir), "car_parts", "car_parts_dataset_with_missing_values.tsf"))
    pos = {s: i for i, s in enumerate(original.ids())}
    Y, _ = from_ragged([original.values[pos[s]] for s in ids])
    return Y
