"""Shared plumbing for experiment drivers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.loaders import load_panel
from src.data.panel import Panel
from src.evaluation.origins import OriginDesign, build_origin_design, final_holdout_design
from src.utilities.config import get_dotted
from src.utilities.forecast_store import ForecastStore
from src.utilities.io import write_parquet
from src.utilities.logging_utils import EventLog


def horizons(cfg: dict, dataset: str) -> list[int]:
    return [int(h) for h in get_dotted(cfg, f"evaluation.horizons.{dataset}")]


def design_for(cfg: dict, panel: Panel, include_validation: bool = True) -> OriginDesign:
    spec = get_dotted(cfg, f"evaluation.origins.{panel.name}")
    return build_origin_design(panel, spec, horizons(cfg, panel.name), include_validation,
                               get_dotted(cfg, "evaluation.max_origins_override"))


def holdout_design(cfg: dict, panel: Panel) -> OriginDesign | None:
    spec = get_dotted(cfg, f"evaluation.final_holdout.{panel.name}")
    if not spec or not panel.extras.get("has_final_holdout", False):
        return None
    return final_holdout_design(panel, int(spec["origin"]), int(spec["horizon"]))


def store(cfg: dict, experiment: str) -> ForecastStore:
    return ForecastStore(Path(cfg["paths"]["predictions"]), experiment=experiment)


def event_log(cfg: dict, name: str) -> EventLog:
    return EventLog(Path(cfg["paths"]["logs"]) / f"{name}_events.jsonl")


def metrics_dir(cfg: dict) -> Path:
    p = Path(cfg["paths"]["metrics"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_design(cfg: dict, design: OriginDesign, tag: str = "benchmark") -> None:
    d = metrics_dir(cfg) / "designs"
    write_parquet(design.table, d / f"{design.dataset}_{tag}_origins.parquet")
    write_parquet(design.tasks, d / f"{design.dataset}_{tag}_tasks.parquet")


def load_design_table(cfg: dict, dataset: str, tag: str = "benchmark") -> pd.DataFrame:
    return pd.read_parquet(metrics_dir(cfg) / "designs" / f"{dataset}_{tag}_origins.parquet")


def models_for(cfg: dict, dataset: str, requested: list[str] | None = None, kind: str = "benchmark") -> list[str]:
    if kind == "benchmark":
        names = list(get_dotted(cfg, "experiment.models", []))
        exclude = set(get_dotted(cfg, f"experiment.exclude_models.{dataset}", []) or [])
        if get_dotted(cfg, "experiment.exclude_lagllama", False):
            exclude |= {m for m in names if get_dotted(cfg, f"models.{m}.family") == "lag_llama"}
        names = [m for m in names if m not in exclude]
    else:
        names = list(get_dotted(cfg, f"experiment.control_models.{dataset}", []) or [])
    if requested:
        return list(requested)
    return names


def panel(cfg: dict, dataset: str, purpose: str = "benchmark") -> Panel:
    return load_panel(cfg, dataset, purpose)
