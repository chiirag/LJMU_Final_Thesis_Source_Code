"""RQ4 operational cost analysis (Section 5.5, 6.3; Tables 5.11, 6.2; Figures 5.8, 6.2, 6.3).

Timing inputs come from one of two sources (``cost.timing_source``):
* ``measured``  - ``outputs/benchmarks/serving_summary.parquet`` written by run_compute_benchmarks
* ``scenario``  - a named scenario in ``configs/cost_assumptions.yaml`` (e.g. the illustrative
  inputs stated in the dissertation), clearly labelled in every output
Prices, utilisation, overheads and refit schedules always come from cost_assumptions.yaml.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.economics.costs import (Rates, SystemProfile, catalogue_growth, cost_table, crossing_table,
                                 dedicated_reservation_cost, load_frequency_cost, pareto_frontier, sensitivity_grid)
from src.experiments import common
from src.utilities.config import get_dotted
from src.utilities.io import write_json, write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.cost")


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) else 0.0


def system_profiles(cfg: dict) -> tuple[dict[str, SystemProfile], str]:
    cc = get_dotted(cfg, "cost")
    source = cc.get("timing_source", "measured")
    profiles: dict[str, SystemProfile] = {}
    if source == "measured":
        path = Path(cfg["paths"]["benchmarks"]) / "serving_summary.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/run_compute_benchmarks.py or set cost.timing_source")
        bench = pd.read_parquet(path)
        for _, r in bench.iterrows():
            profiles[r["model"]] = SystemProfile(
                name=r["model"], serve_ms_per_series=float(r["p50_ms_per_series"]), serve_tier=r["tier"],
                load_seconds=_num(r.get("cold_load_seconds")), load_tier=r["tier"],
                refit_seconds=_num(r.get("feature_seconds_per_refit")) + _num(r.get("fit_seconds_per_refit")),
                refit_tier="cpu", meta={"source": "measured"})
        label = "measured"
    else:
        scen = get_dotted(cfg, f"cost.scenarios.{source}")
        if scen is None:
            raise KeyError(f"cost.scenarios.{source} not defined")
        for name, p in scen["systems"].items():
            profiles[name] = SystemProfile(name=name, **{k: v for k, v in p.items() if k in SystemProfile.__dataclass_fields__})
        label = f"scenario:{source}"
    for name, extra in (cc.get("system_overrides") or {}).items():
        if name in profiles:
            for k, v in extra.items():
                setattr(profiles[name], k, v)
    return profiles, label


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    cc = get_dotted(cfg, "cost")
    profiles, label = system_profiles(cfg)
    rates = Rates(**cc["rates"])
    schedules = {k: float(v) for k, v in cc["refit_schedules"].items()}
    frozen_name, tree_name = cc["comparison"]["frozen"], cc["comparison"]["refitted"]
    frozen, tree = profiles[frozen_name], profiles[tree_name]
    volumes = [float(v) for v in cc["volumes"]]
    out: dict[str, pd.DataFrame] = {}
    out["table_5_11"] = cost_table([frozen, tree], volumes, schedules, rates, {frozen_name})
    out["crossings"] = crossing_table(frozen, tree, schedules, rates)
    grid = np.logspace(np.log10(min(volumes)), np.log10(max(volumes)), 200)
    curves = []
    for N in grid:
        curves.append({"annual_forecasts": N, "system": frozen_name, "cadence": "all", "cost": frozen.annual_cost(N, rates, 0)})
        for lab, R in schedules.items():
            curves.append({"annual_forecasts": N, "system": tree_name, "cadence": lab, "cost": tree.annual_cost(N, rates, R)})
    out["figure_5_8"] = pd.DataFrame(curves)
    sens = cc["sensitivity"]
    out["figure_6_2"] = sensitivity_grid(frozen, tree, rates, float(schedules[sens.get("cadence", "weekly")]),
                                         [float(x) for x in sens["gpu_prices"]], [float(x) for x in sens["gpu_utilisations"]],
                                         [float(x) for x in sens["refit_allocations"]])
    cpu_rows = []
    for cpu in sens.get("cpu_prices", []):
        r2 = Rates(rates.gpu_per_hour, float(cpu), rates.gpu_utilisation, rates.cpu_utilisation)
        c = crossing_table(frozen, tree, {sens.get("cadence", "weekly"): schedules[sens.get("cadence", "weekly")]}, r2)
        cpu_rows.append(c.assign(cpu_per_hour=float(cpu)))
    if cpu_rows:
        out["cpu_price_sensitivity"] = pd.concat(cpu_rows, ignore_index=True)
    ov = cc.get("fixed_overhead", {})
    overhead = float(ov.get("platform_usd", 0)) + float(ov.get("labour_hours", 0)) * float(ov.get("labour_rate", 0))
    unequal = []
    for fo_frozen in ov.get("unequal_overheads_frozen", []):
        f2 = SystemProfile(**{**frozen.__dict__, "fixed_overhead_usd": float(fo_frozen)})
        t2 = SystemProfile(**{**tree.__dict__, "fixed_overhead_usd": overhead})
        c = crossing_table(f2, t2, {"weekly": schedules.get("weekly", 52.0)}, rates)
        unequal.append(c.assign(frozen_overhead=float(fo_frozen), tree_overhead=overhead))
    if unequal:
        out["overhead_sensitivity"] = pd.concat(unequal, ignore_index=True)
    growth = cc.get("catalogue_growth")
    if growth:
        out["catalogue_growth"] = catalogue_growth(
            SystemProfile(**{**frozen.__dict__}), SystemProfile(**{**tree.__dict__, "catalogue_reference": float(growth["reference"])}),
            rates, float(schedules[growth.get("cadence", "weekly")]), [float(k) for k in growth["catalogue_sizes"]],
            float(growth["issues_per_series"]), [float(e) for e in growth["exponents"]])
    out["load_frequency"] = pd.DataFrame([{"system": s.name, "extra_loads": 364,
                                           "extra_cost_usd": load_frequency_cost(s, rates, 364)} for s in (frozen, tree)])
    out["dedicated_reservation"] = pd.DataFrame([{"tier": "gpu", "rate": rates.gpu_per_hour,
                                                  "annual_usd": dedicated_reservation_cost(rates.gpu_per_hour)}])
    # Pareto (Figure 6.3): active cost at a reference volume/cadence vs M5 28-day WIS
    pareto_cfg = cc.get("pareto", {})
    prob_path = common.metrics_dir(cfg) / "benchmark_probabilistic_scores.parquet"
    if prob_path.exists():
        prob = pd.read_parquet(prob_path)
        sel = prob[(prob["dataset"] == pareto_cfg.get("dataset", "m5")) & (prob["horizon"] == int(pareto_cfg.get("horizon", 28)))
                   & (prob["mask"] == "all_targets") & (prob["group"] == "benchmark")]
        N = float(pareto_cfg.get("volume", 1e6))
        R = float(schedules[pareto_cfg.get("cadence", "weekly")])
        rows = []
        for _, r in sel.iterrows():
            if r["model"] in profiles:
                p = profiles[r["model"]]
                refits = 0.0 if r["model"].startswith(("chronos", "lag_llama")) else R
                rows.append({"model": r["model"], "wis": r["wis"], "annual_cost": p.annual_cost(N, rates, refits)})
        if rows:
            out["figure_6_3"] = pareto_frontier(pd.DataFrame(rows))
    out["table_6_2"] = pd.DataFrame([
        {"input": "Hardware prices and utilisation", "annual_treatment": "busy seconds x USD/hour / 3,600, divided by effective utilisation for proportionally allocated rental",
         "interpretation": "report a reserved tier separately; do not charge the same idle time twice",
         "configured_value": f"GPU {rates.gpu_per_hour}/h, CPU {rates.cpu_per_hour}/h, util {rates.gpu_utilisation}/{rates.cpu_utilisation}"},
        {"input": "Refit frequency and share", "annual_treatment": "refreshes x attributed fraction x (feature + fitting) cost",
         "interpretation": "daily 365, weekly 52, monthly 12, quarterly 4; report catalogue size independently",
         "configured_value": str(schedules)},
        {"input": "Feature and loading work", "annual_treatment": "per-issue joins and per-load initialisation on the resource that performs them",
         "interpretation": "one annual load is a scenario; a short-lived job reloads every issue",
         "configured_value": f"loads/year frozen={frozen.loads_per_year}, tree={tree.loads_per_year}"},
        {"input": "Fixed overhead", "annual_treatment": "storage, orchestration, monitoring and maintenance per service",
         "interpretation": "equal overheads cancel in the crossing; unequal ones move it", "configured_value": f"USD {overhead:,.0f}"},
        {"input": "Forecast cadence and count", "annual_treatment": "series x issues per series x horizon variants if separately generated",
         "interpretation": "cadence changes batch fill, path budget and storage", "configured_value": f"volumes {volumes}"},
    ])
    mdir = common.metrics_dir(cfg) / "cost"
    for k, df in out.items():
        write_parquet(df.assign(timing_source=label), mdir / f"{k}.parquet")
    write_json({"timing_source": label, "rates": cc["rates"], "schedules": schedules,
                "profiles": {k: v.__dict__ for k, v in profiles.items()}}, mdir / "cost_inputs.json")
    return out
