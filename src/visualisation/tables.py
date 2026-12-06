"""Builders for every computational table, numbered as in the dissertation.

Each builder reads metric files written by the experiment drivers and returns a frame whose
first column ``row_key`` is a canonical identifier (model id, panel, scenario). All builders
are combined into ``outputs/tables/results_long.csv`` (table_id, row_key, column_key, value,
source), which the report and the manuscript comparison workbook consume.
Exports: CSV, Excel, Markdown and LaTeX.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.aggregation import contrasts
from src.utilities.config import get_dotted
from src.utilities.logging_utils import get_logger
from src.visualisation.style import DATASET_LABELS, MODEL_ORDER, label

log = get_logger("visualisation.tables")


class Metrics:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dir = Path(cfg["paths"]["metrics"])
        self.bench = Path(cfg["paths"]["benchmarks"])

    def read(self, rel: str) -> pd.DataFrame | None:
        p = (self.bench / rel[len("bench:"):]) if rel.startswith("bench:") else (self.dir / rel)
        if not p.exists():
            log.warning("Missing metrics file %s", p)
            return None
        return pd.read_parquet(p)


def _order(df: pd.DataFrame, col: str = "model") -> pd.DataFrame:
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    return df.assign(_o=df[col].map(lambda m: rank.get(m, 99))).sort_values(["_o", col]).drop(columns="_o")


def _longest(cfg: dict) -> dict[str, int]:
    return {ds: max(int(h) for h in hs) for ds, hs in (get_dotted(cfg, "evaluation.horizons") or {}).items()}


def _point(m: Metrics, experiment: str = "benchmark", group: str = "benchmark", mask: str = "all_targets") -> pd.DataFrame | None:
    df = m.read(f"{experiment}_point_scores.parquet" if group == "benchmark" else f"{experiment}_control_scores.parquet")
    if df is None:
        return None
    return df[(df["mask"] == mask) & (df["group"] == group)]


# ------------------------------------------------------------------ Chapter 4
def table_4_1(m: Metrics) -> pd.DataFrame | None:
    df = m.read("eda/table_4_1.parquet")
    return None if df is None else df.rename(columns={"panel": "row_key"})


def table_4_2(m: Metrics) -> pd.DataFrame | None:
    df = m.read("eda/table_4_2.parquet")
    return None if df is None else df.rename(columns={"panel": "row_key"})


def table_4_3(m: Metrics) -> pd.DataFrame | None:
    df = m.read("eda/table_4_3.parquet")
    return None if df is None else df.rename(columns={"panel": "row_key"})


# ------------------------------------------------------------------ Chapter 5
def table_5_1(m: Metrics) -> pd.DataFrame | None:
    ps = _point(m)
    if ps is None:
        return None
    L = _longest(m.cfg)
    out = None
    for ds, H in L.items():
        sel = ps[(ps["dataset"] == ds) & (ps["horizon"] == H)][["model", "mase"]].rename(columns={"mase": f"{ds}_{H}_mase"})
        out = sel if out is None else out.merge(sel, on="model", how="outer")
    w = m.read("benchmark_wrmsse_summary.parquet")
    if w is not None and "m5" in L:
        sel = w[(w["dataset"] == "m5") & (w["horizon"] == L["m5"])][["model", "wrmsse"]].rename(columns={"wrmsse": f"m5_{L['m5']}_wrmsse"})
        out = out.merge(sel, on="model", how="left")
    out = _order(out[~out["model"].isin(["lgbm_quantile"])])
    out.insert(0, "label", out["model"].map(label))
    return out.rename(columns={"model": "row_key"})


def table_5_1_final_holdout(m: Metrics) -> pd.DataFrame | None:
    w = m.read("final_holdout_wrmsse_summary.parquet")
    ps = _point(m, "final_holdout")
    if w is None:
        return None
    out = w[["model", "wrmsse"]]
    if ps is not None:
        out = out.merge(ps[["model", "mase", "mae"]], on="model", how="left")
    out = _order(out)
    out.insert(0, "label", out["model"].map(label))
    return out.rename(columns={"model": "row_key"})


def table_5_2(m: Metrics) -> pd.DataFrame | None:
    ps = _point(m, "final_holdout", group="controls")
    if ps is None:
        return None
    sel = ps[ps["dataset"] == "m5"][["model", "mae", "rmse", "mase", "n_mase_eligible", "n_cases"]]
    sel.insert(0, "label", sel["model"].map(label))
    return sel.rename(columns={"model": "row_key", "n_cases": "eligible_series"})


def table_5_3(m: Metrics) -> pd.DataFrame | None:
    ps = _point(m)
    if ps is None:
        return None
    pairs = get_dotted(m.cfg, "reporting.contrasts", [])
    c = contrasts(ps, pairs, "mase", float(get_dotted(m.cfg, "evaluation.materiality_threshold", 5.0)))
    c["row_key"] = c["dataset"] + ":" + c["model_a"] + "_vs_" + c["model_b"]
    return c[["row_key", "dataset", "model_a", "model_b", "a", "b", "difference", "gain_pct", "gain_lower", "gain_upper", "material"]]


def table_5_4(m: Metrics) -> pd.DataFrame | None:
    allm = _point(m, group="controls")
    obs = _point(m, group="controls", mask="y_observed")
    if allm is None:
        return None
    cp = allm[allm["dataset"] == "car_parts"]
    out = cp.pivot_table(index="model", columns="horizon", values="mase").add_prefix("mase_").reset_index()
    L = _longest(m.cfg).get("car_parts", 12)
    out = out.merge(cp[cp["horizon"] == L][["model", "mae"]].rename(columns={"mae": f"mae_{L}"}), on="model", how="left")
    if obs is not None:
        o = obs[(obs["dataset"] == "car_parts") & (obs["horizon"] == L)][["model", "mase"]].rename(columns={"mase": f"masked_mase_{L}"})
        out = out.merge(o, on="model", how="left")
    order = ["zero", "naive", "croston", "sba", "tsb", "seasonal_naive"]
    out["_o"] = out["model"].map({k: i for i, k in enumerate(order)}).fillna(99)
    out = out.sort_values("_o").drop(columns="_o")
    out.columns = [str(c) for c in out.columns]
    out.insert(0, "label", out["model"].map(label))
    return out.rename(columns={"model": "row_key"})


def table_5_5(m: Metrics) -> pd.DataFrame | None:
    df = m.read("robustness_table_5_5.parquet")
    return None if df is None else df.rename(columns={"model_group": "row_key"})


def table_5_6(m: Metrics) -> pd.DataFrame | None:
    df = m.read("feature_access/table_5_6.parquet")
    return None if df is None else df.rename(columns={"arm": "row_key"})


def table_5_7(m: Metrics) -> pd.DataFrame | None:
    df = m.read("recovery/table_5_7.parquet")
    return None if df is None else df.rename(columns={"dataset": "row_key"})


def table_5_8(m: Metrics) -> pd.DataFrame | None:
    df = m.read("benchmark_probabilistic_scores.parquet")
    if df is None:
        return None
    L = _longest(m.cfg)
    sel = df[(df["mask"] == "all_targets") & (df["group"] == "benchmark") &
             (df.apply(lambda r: r["horizon"] == L.get(r["dataset"]), axis=1))]
    cols = ["dataset", "model", "wis", "cov_80", "width_80", "cov_95", "width_95", "crps", "wis_crps_ratio",
            "crossing_rate_raw", "n_cells"]
    out = sel[cols].copy()
    out["row_key"] = out["dataset"] + ":" + out["model"]
    out.insert(0, "label", out["dataset"].map(DATASET_LABELS) + " - " + out["model"].map(label))
    return out[["row_key"] + [c for c in out.columns if c != "row_key"]]


def table_5_9(m: Metrics) -> pd.DataFrame | None:
    df = m.read("benchmark_probabilistic_scores.parquet")
    if df is None:
        return None
    L = _longest(m.cfg).get("car_parts", 12)
    sel = df[(df["dataset"] == "car_parts") & (df["model"] == "empirical_prefix") & (df["horizon"] == L)]
    out = sel[["mask", "crps", "wis", "cov_80", "width_80", "cov_95", "width_95", "n_cells"]]
    return out.rename(columns={"mask": "row_key"})


def table_5_10(m: Metrics) -> pd.DataFrame | None:
    df = m.read("bench:serving_summary.parquet")
    if df is None:
        return None
    cols = [c for c in ["model", "tier", "cold_load_seconds", "p50_ms_per_series", "p95_ms_per_series", "peak_ram_gb",
                        "peak_vram_gb", "throughput_series_per_s_derived", "batch_size", "param_count",
                        "feature_seconds_per_refit", "fit_seconds_per_refit", "failures"] if c in df]
    out = _order(df[cols])
    out.insert(0, "label", out["model"].map(label))
    return out.rename(columns={"model": "row_key"})


def table_5_11(m: Metrics) -> pd.DataFrame | None:
    df = m.read("cost/table_5_11.parquet")
    if df is None:
        return None
    return df.assign(row_key=df["annual_forecasts"].map(lambda v: f"{v:,.0f}"))


def table_crossings(m: Metrics) -> pd.DataFrame | None:
    df = m.read("cost/crossings.parquet")
    return None if df is None else df.rename(columns={"cadence": "row_key"})


# ------------------------------------------------------------------ Chapter 6, appendices
def table_6_1(m: Metrics) -> pd.DataFrame | None:
    df = m.read("inventory/table_6_1.parquet")
    return None if df is None else df.rename(columns={"category": "row_key"})


def table_6_2(m: Metrics) -> pd.DataFrame | None:
    df = m.read("cost/table_6_2.parquet")
    return None if df is None else df.rename(columns={"input": "row_key"})


def table_C_1(m: Metrics) -> pd.DataFrame | None:
    df = m.read("supplementary/table_C_1.parquet")
    return None if df is None else df.assign(row_key=df["sd"].astype(str) + "/" + df["mean_shift"].astype(str))


def table_C_2(m: Metrics) -> pd.DataFrame | None:
    df = m.read("supplementary/table_C_2.parquet")
    return None if df is None else df.rename(columns={"information": "row_key"})


def table_D_1(m: Metrics) -> pd.DataFrame | None:
    df = m.read("eda/table_D_1.parquet")
    return None if df is None else df.assign(row_key=df["level"].astype(str))


def _rolling(m: Metrics, ds: str, with_wrmsse: bool) -> pd.DataFrame | None:
    ps = _point(m)
    if ps is None:
        return None
    sel = ps[ps["dataset"] == ds]
    out = sel.pivot_table(index="model", columns="horizon", values="mase").add_prefix("mase_").reset_index()
    if with_wrmsse:
        w = m.read("benchmark_wrmsse_summary.parquet")
        if w is not None:
            ww = w[w["dataset"] == ds].pivot_table(index="model", columns="horizon", values="wrmsse").add_prefix("wrmsse_").reset_index()
            out = out.merge(ww, on="model", how="left")
    out.columns = [str(c) for c in out.columns]
    out = _order(out[~out["model"].isin(["lgbm_quantile"])])
    out.insert(0, "label", out["model"].map(label))
    return out.rename(columns={"model": "row_key"})


def table_H_1(m: Metrics):
    return _rolling(m, "m5", True)


def table_H_2(m: Metrics):
    return _rolling(m, "dominick", False)


def table_H_3(m: Metrics):
    return _rolling(m, "car_parts", False)


def table_completion(m: Metrics) -> pd.DataFrame | None:
    ps = m.read("benchmark_point_scores.parquet")
    if ps is None:
        return None
    sel = ps[ps["mask"] == "all_targets"][["dataset", "model", "horizon", "n_design_cases", "n_produced_cases",
                                           "completion_rate", "n_cases", "n_mase_eligible", "mase_eligibility_rate"]]
    return sel.assign(row_key=sel["dataset"] + ":" + sel["model"] + ":" + sel["horizon"].astype(str))


BUILDERS: dict[str, tuple[str, Callable[[Metrics], pd.DataFrame | None]]] = {
    "table_4_1": ("archive_profiles", table_4_1),
    "table_4_2": ("series_variation", table_4_2),
    "table_4_3": ("level_change", table_4_3),
    "table_5_1": ("longest_horizon_results", table_5_1),
    "table_5_1b": ("m5_final_holdout", table_5_1_final_holdout),
    "table_5_2": ("m5_bottom_controls", table_5_2),
    "table_5_3": ("longest_horizon_contrasts", table_5_3),
    "table_5_4": ("car_parts_controls", table_5_4),
    "table_5_5": ("event_degradation", table_5_5),
    "table_5_6": ("feature_access", table_5_6),
    "table_5_7": ("recovery", table_5_7),
    "table_5_8": ("probabilistic_results", table_5_8),
    "table_5_9": ("empirical_distribution_control", table_5_9),
    "table_5_10": ("compute_benchmarks", table_5_10),
    "table_5_11": ("annual_cost", table_5_11),
    "table_5_12": ("cost_crossings", table_crossings),
    "table_6_1": ("replenishment_scenarios", table_6_1),
    "table_6_2": ("service_cost_inputs", table_6_2),
    "table_C_1": ("gaussian_scores", table_C_1),
    "table_C_2": ("information_access_simulation", table_C_2),
    "table_D_1": ("m5_hierarchy", table_D_1),
    "table_H_1": ("m5_rolling_results", table_H_1),
    "table_H_2": ("dominick_rolling_results", table_H_2),
    "table_H_3": ("car_parts_rolling_results", table_H_3),
    "table_G_x": ("completion_and_eligibility", table_completion),
}


def export(df: pd.DataFrame, out_dir: Path, stem: str, formats=("csv", "xlsx", "md", "tex"), decimals: int = 3) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rounded = df.copy()
    for c in rounded.select_dtypes(include=[np.number]).columns:
        rounded[c] = rounded[c].round(decimals)
    if "csv" in formats:
        df.to_csv(out_dir / f"{stem}.csv", index=False)  # full precision
    if "xlsx" in formats:
        rounded.to_excel(out_dir / f"{stem}.xlsx", index=False)
    if "md" in formats:
        (out_dir / f"{stem}.md").write_text(rounded.to_markdown(index=False), encoding="utf-8")
    if "tex" in formats:
        (out_dir / f"{stem}.tex").write_text(rounded.to_latex(index=False, escape=True, float_format=f"%.{decimals}f"),
                                            encoding="utf-8")


def to_long(table_id: str, df: pd.DataFrame, source: str) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).columns
    long = df[["row_key", *num]].melt(id_vars="row_key", var_name="column_key", value_name="value")
    long.insert(0, "table_id", table_id)
    long["source"] = source
    return long


def build_all(cfg: dict, only: list[str] | None = None, formats=("csv", "xlsx", "md", "tex")) -> pd.DataFrame:
    m = Metrics(cfg)
    out_dir = Path(cfg["paths"]["tables"])
    longs = []
    for tid, (suffix, fn) in BUILDERS.items():
        if only and tid not in only:
            continue
        try:
            df = fn(m)
        except Exception as exc:  # noqa: BLE001 - one missing input must not stop the other tables
            log.error("Could not build %s: %s", tid, exc)
            continue
        if df is None or df.empty:
            continue
        stem = f"{tid}_{suffix}"
        export(df, out_dir, stem, formats)
        longs.append(to_long(tid, df, f"outputs/tables/{stem}.csv"))
        log.info("Wrote %s", stem)
    long = pd.concat(longs, ignore_index=True) if longs else pd.DataFrame(columns=["table_id", "row_key", "column_key", "value", "source"])
    long.to_csv(out_dir / "results_long.csv", index=False)
    return long
