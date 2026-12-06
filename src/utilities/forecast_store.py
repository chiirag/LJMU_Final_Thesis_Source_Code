"""Structured, resumable storage of forecast-level outputs.

Layout (one partition per dataset, model and origin index)::

    outputs/predictions/<dataset>/<model>/origin=<j>.parquet          long-form records
    outputs/predictions/<dataset>/<model>/samples/origin=<j>.npz       sample trajectories
    outputs/predictions/<dataset>/<model>/_partition_index.json         cache keys per partition

Every metric reported by the repository is recomputed from these records, so results can
be audited or re-scored without re-running any model. A partition is written atomically;
an existing partition with a matching cache key is skipped on resume.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.utilities.io import write_parquet

QUANTILE_LEVELS: tuple[float, ...] = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)


def qcol(tau: float) -> str:
    """Column name for a quantile level, e.g. 0.025 -> 'q_0.025'."""
    return f"q_{tau:.3f}"


QUANTILE_COLUMNS = [qcol(t) for t in QUANTILE_LEVELS]

RECORD_COLUMNS = [
    "dataset", "series_id", "model", "model_revision", "origin_id", "origin_time", "forecast_horizon",
    "lead", "target_time", "y_true", "y_observed", "point", "point_functional", *QUANTILE_COLUMNS,
    "crps_cell", "crps_method", "n_samples", "scale_mase", "scale_rmsse", "mase_eligible", "rmsse_eligible",
    "context_length", "feature_arm", "refit_policy", "seed", "fallback", "runtime_s", "sample_row",
]


@dataclass
class PartitionKey:
    dataset: str
    model: str
    origin_id: int
    experiment: str = "benchmark"

    def stem(self) -> str:
        return f"origin={self.origin_id:03d}"


@dataclass
class ForecastStore:
    root: Path
    experiment: str = "benchmark"
    _index_cache: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # ---------------------------------------------------------------- paths
    def model_dir(self, dataset: str, model: str) -> Path:
        return self.root / self.experiment / dataset / model

    def record_path(self, key: PartitionKey) -> Path:
        return self.model_dir(key.dataset, key.model) / f"{key.stem()}.parquet"

    def sample_path(self, key: PartitionKey) -> Path:
        return self.model_dir(key.dataset, key.model) / "samples" / f"{key.stem()}.npz"

    def _index_path(self, dataset: str, model: str) -> Path:
        return self.model_dir(dataset, model) / "_partition_index.json"

    # ---------------------------------------------------------------- cache index
    def _load_index(self, dataset: str, model: str) -> dict:
        p = self._index_path(dataset, model)
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def is_complete(self, key: PartitionKey, cache_key: str) -> bool:
        idx = self._load_index(key.dataset, key.model)
        entry = idx.get(key.stem())
        return bool(entry and entry.get("cache_key") == cache_key and self.record_path(key).exists())

    def _mark_complete(self, key: PartitionKey, cache_key: str, extra: dict[str, Any]) -> None:
        idx = self._load_index(key.dataset, key.model)
        idx[key.stem()] = {"cache_key": cache_key, **extra}
        p = self._index_path(key.dataset, key.model)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(idx, fh, indent=2, default=str)
        tmp.replace(p)

    # ---------------------------------------------------------------- write / read
    def write_partition(
        self,
        key: PartitionKey,
        records: pd.DataFrame,
        cache_key: str,
        samples: np.ndarray | None = None,
        sample_series_ids: Iterable[str] | None = None,
        raw_samples: np.ndarray | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        missing = [c for c in RECORD_COLUMNS if c not in records.columns]
        for c in missing:
            records[c] = np.nan
        records = records[RECORD_COLUMNS + [c for c in records.columns if c not in RECORD_COLUMNS]]
        if samples is not None:
            sp = self.sample_path(key)
            sp.parent.mkdir(parents=True, exist_ok=True)
            payload = {"samples": samples.astype(np.float32), "series_ids": np.asarray(list(sample_series_ids or []))}
            if raw_samples is not None:
                payload["raw_samples"] = raw_samples.astype(np.float32)
            tmp = sp.with_name(sp.stem + ".tmp.npz")
            np.savez_compressed(tmp, **payload)
            tmp.replace(sp)
        write_parquet(records, self.record_path(key))
        self._mark_complete(key, cache_key, {"rows": int(len(records)), **(extra or {})})

    def list_partitions(self, dataset: str, model: str) -> list[Path]:
        d = self.model_dir(dataset, model)
        return sorted(d.glob("origin=*.parquet")) if d.exists() else []

    def list_models(self, dataset: str) -> list[str]:
        d = self.root / self.experiment / dataset
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []

    def load(self, dataset: str, models: Iterable[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
        frames = []
        for model in models or self.list_models(dataset):
            for p in self.list_partitions(dataset, model):
                frames.append(pd.read_parquet(p, columns=columns))
        if not frames:
            return pd.DataFrame(columns=columns or RECORD_COLUMNS)
        return pd.concat(frames, ignore_index=True)

    def load_samples(self, dataset: str, model: str, origin_id: int) -> dict[str, np.ndarray] | None:
        p = self.sample_path(PartitionKey(dataset, model, origin_id, self.experiment))
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
