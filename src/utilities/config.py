"""YAML configuration loading with ``includes`` and deep-merge overrides.

A profile file (``configs/full.yaml`` etc.) lists shared files under ``includes``.
Included files are merged in order, then the profile's own keys override them.
Command-line overrides use dotted keys, e.g. ``--set models.chronos.batch_size=32``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Recursively merge ``override`` into a copy of ``base``.

    Dictionaries merge key by key; any other value type (lists included) is replaced.
    """
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a mapping at top level.")
    return data


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """Load a profile configuration, resolving ``includes`` relative to the file."""
    path = Path(path)
    if not path.is_absolute():
        candidate = REPO_ROOT / path
        path = candidate if candidate.exists() else path.resolve()
    raw = _read_yaml(path)
    merged: dict = {}
    for inc in raw.pop("includes", []) or []:
        inc_path = (path.parent / inc).resolve()
        merged = deep_merge(merged, load_config(inc_path))
    merged = deep_merge(merged, raw)
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not key or not _:
            raise ValueError(f"Override '{item}' must look like dotted.key=value")
        set_dotted(merged, key.strip(), yaml.safe_load(value))
    merged.setdefault("_meta", {})["config_path"] = str(path)
    resolve_paths(merged)
    return merged


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def get_dotted(cfg: Mapping, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def resolve_paths(cfg: dict) -> None:
    """Turn relative entries under ``paths`` into absolute paths anchored at the repo root."""
    paths = cfg.setdefault("paths", {})
    defaults = {
        "raw": "data/raw",
        "processed": "data/processed",
        "outputs": "outputs",
        "predictions": "outputs/predictions",
        "metrics": "outputs/metrics",
        "tables": "outputs/tables",
        "figures": "outputs/figures",
        "benchmarks": "outputs/benchmarks",
        "manifests": "outputs/manifests",
        "reports": "outputs/reports",
        "logs": "logs",
        "model_cache": "data/model_cache",
    }
    for key, default in defaults.items():
        value = Path(paths.get(key, default))
        if not value.is_absolute():
            value = REPO_ROOT / value
        paths[key] = str(value)


def config_hash(cfg: Mapping, keys: Iterable[str] | None = None) -> str:
    """Stable short hash of (a subset of) a configuration, used in cache keys."""
    payload = {k: cfg.get(k) for k in keys} if keys is not None else dict(cfg)
    payload.pop("_meta", None)
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def validate_full_profile(cfg: Mapping) -> None:
    """Refuse configurations that would silently shrink the full research population.

    The full research profile must not subsample series, drop origins or swap Chronos
    checkpoints. Smoke, CPU and GPU profiles may do so explicitly.
    """
    profile = get_dotted(cfg, "profile.name")
    if profile != "full":
        return
    problems = []
    for ds in ("m5", "dominick", "car_parts"):
        sub = get_dotted(cfg, f"datasets.{ds}.subsample_series")
        if sub not in (None, False, 0):
            problems.append(f"datasets.{ds}.subsample_series={sub}")
    if get_dotted(cfg, "datasets.dominick.benchmark_sample_size") != 20000:
        problems.append("datasets.dominick.benchmark_sample_size must be 20000 in the full profile")
    expected = {"chronos_mini", "chronos_small", "chronos_base", "chronos_large"}
    enabled = {m for m in get_dotted(cfg, "experiment.models", []) if m.startswith("chronos")}
    if not expected.issubset(enabled):
        problems.append(f"full profile must run all Chronos-T5 checkpoints, got {sorted(enabled)}")
    for name in expected:
        ckpt = get_dotted(cfg, f"models.{name}.checkpoint", "")
        size = name.split("_")[1]
        if ckpt != f"amazon/chronos-t5-{size}":
            problems.append(f"models.{name}.checkpoint must be amazon/chronos-t5-{size}, got {ckpt}")
    if get_dotted(cfg, "evaluation.max_origins_override") not in (None, False):
        problems.append("evaluation.max_origins_override must be null in the full profile")
    if problems:
        raise ValueError("Full research profile violates population guarantees:\n  - " + "\n  - ".join(problems))


def save_config_snapshot(cfg: Mapping, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), fh, sort_keys=False)
