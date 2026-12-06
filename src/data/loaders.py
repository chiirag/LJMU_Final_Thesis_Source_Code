"""Configuration-driven panel preparation and loading.

``prepare_all`` converts raw archives into processed panels once. ``load_panel`` returns the
population used by a given purpose:

* ``profile``   the complete release (archive profiling, Chapter 4)
* ``benchmark`` the model-benchmark population (Dominick: persisted sample of up to 20,000)

Smoke and resource-limited profiles may set ``subsample_series``; the full research profile
rejects that setting (``validate_full_profile``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data import m5 as m5mod
from src.data import monash
from src.data.panel import Panel
from src.utilities.config import get_dotted
from src.utilities.logging_utils import get_logger

log = get_logger("data.loaders")

DATASETS = ("m5", "dominick", "car_parts")


def prepare_all(cfg: dict, datasets: tuple[str, ...] = DATASETS) -> dict[str, Path]:
    raw = Path(cfg["paths"]["raw"])
    out = Path(cfg["paths"]["processed"])
    written = {}
    for ds in datasets:
        log.info("Preparing %s", ds)
        if ds == "m5":
            panel = m5mod.build_panel(raw)
        elif ds == "dominick":
            panel = monash.build_dominick_panel(raw)
        elif ds == "car_parts":
            panel = monash.build_car_parts_panel(raw)
        else:
            raise KeyError(ds)
        panel.save(out)
        written[ds] = out
    return written


def load_panel(cfg: dict, dataset: str, purpose: str = "benchmark") -> Panel:
    processed = Path(cfg["paths"]["processed"])
    panel = Panel.load(processed, dataset)
    dcfg = get_dotted(cfg, f"datasets.{dataset}", {}) or {}
    if purpose == "benchmark" and dataset == "dominick":
        n = int(dcfg.get("benchmark_sample_size", 20000))
        sample_path = processed / dcfg.get("sample_ids_file", "dominick_benchmark_sample_ids.csv")
        idx = monash.persistent_sample_ids(
            panel, sample_path, n=n, seed=int(dcfg.get("sample_seed", 20261204)),
            n_length_bins=int(dcfg.get("strata_length_bins", 5)),
            n_volatility_bins=int(dcfg.get("strata_volatility_bins", 5)),
        )
        panel = panel.subset(idx)
    sub = dcfg.get("subsample_series")
    if purpose == "benchmark" and sub:
        rng = np.random.default_rng(int(dcfg.get("subsample_seed", 20261204)))
        k = min(int(sub), panel.n_series)
        idx = np.sort(rng.choice(panel.n_series, size=k, replace=False))
        log.warning("Subsampling %s to %d series (profile=%s)", dataset, k, get_dotted(cfg, "profile.name"))
        panel = panel.subset(idx)
    return panel
