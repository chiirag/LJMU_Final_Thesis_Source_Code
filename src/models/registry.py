"""Build model adapters from configuration.

``models.yaml`` defines each model under ``models.<name>`` with a ``family`` key and its
parameters; dataset-specific overrides live under ``models.<name>.datasets.<dataset>``.
Heavy dependencies (torch, chronos, lag_llama, lightgbm) are imported lazily by adapters,
so the Lag-Llama environment can build only the models it needs.
"""
from __future__ import annotations

from typing import Any

from src.models.base import Forecaster
from src.utilities.config import deep_merge, get_dotted


def model_config(cfg: dict, name: str, dataset: str) -> dict[str, Any]:
    base = dict(get_dotted(cfg, f"models.{name}", {}) or {})
    if not base:
        raise KeyError(f"Model '{name}' not defined under models in the configuration")
    per_ds = base.pop("datasets", {}) or {}
    merged = deep_merge(base, per_ds.get(dataset, {}) or {})
    merged.setdefault("seed", int(get_dotted(cfg, "experiment.seed", 20261204)))
    return merged


def build_model(cfg: dict, name: str, dataset: str, overrides: dict | None = None) -> Forecaster:
    mc = deep_merge(model_config(cfg, name, dataset), overrides or {})
    family = mc.pop("family")
    if family == "zero":
        from src.models.simple import ZeroForecaster
        m = ZeroForecaster(**mc)
    elif family == "naive":
        from src.models.simple import NaiveForecaster
        m = NaiveForecaster(**mc)
    elif family == "seasonal_naive":
        from src.models.simple import SeasonalNaiveForecaster
        m = SeasonalNaiveForecaster(**mc)
    elif family == "moving_average":
        from src.models.simple import MovingAverageForecaster
        m = MovingAverageForecaster(**mc)
    elif family in ("croston", "sba"):
        from src.models.intermittent import CrostonForecaster
        m = CrostonForecaster(variant=family, **{k: v for k, v in mc.items() if k != "variant"})
    elif family == "tsb":
        from src.models.intermittent import TSBForecaster
        m = TSBForecaster(**mc)
    elif family == "empirical":
        from src.models.empirical import EmpiricalDistributionForecaster
        m = EmpiricalDistributionForecaster(**mc)
    elif family == "arima":
        from src.models.statistical import ARIMAForecaster
        m = ARIMAForecaster(**mc)
    elif family == "ets":
        from src.models.statistical import ETSForecaster
        m = ETSForecaster(**mc)
    elif family == "lightgbm":
        from src.models.lightgbm_models import LightGBMForecaster
        m = LightGBMForecaster(name=name, **mc)
    elif family == "chronos":
        from src.models.chronos_adapter import ChronosForecaster
        m = ChronosForecaster(name=name, **mc)
    elif family == "lag_llama":
        from src.models.lagllama_adapter import LagLlamaForecaster
        m = LagLlamaForecaster(**mc)
    else:
        raise ValueError(f"Unknown model family '{family}' for model '{name}'")
    m.name = name
    return m
