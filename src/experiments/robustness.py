"""RQ2 - demand regimes, degradation, bias and recovery (Section 5.3, Table 5.5, Figure 5.3).

Steps
1. label every target cell retrospectively (``src.evaluation.events``); labels are saved and
   joined to stored forecasts only here, after forecasting is complete
2. event-to-normal ratios of mean absolute scaled error per model group, per regime; the
   scheduled column is M5-only, shock and shift columns pool panels (scale-free ratios only)
3. forecast bias (forecast - actual) on scheduled M5 rows in sales units; pooled raw biases
   are written for completeness but flagged as not comparable across units
4. event counts and cell denominators
5. first-return recovery (in origins) after detected structural shifts for 5/10/20% bands

The frozen LightGBM arm is produced here (refit policy ``frozen``) if it is configured.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import aggregation as agg
from src.evaluation.backtest import run_model
from src.evaluation.events import EventConfig, attach_regimes, degradation_table, event_counts, label_panel
from src.evaluation.metrics import cell_scaled_errors
from src.evaluation.recovery import model_recovery
from src.experiments import common
from src.models.registry import build_model, model_config
from src.utilities.config import get_dotted
from src.utilities.io import write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.robustness")


def generate_frozen_tree(cfg: dict, datasets: list[str], resume: bool = True) -> None:
    from src.experiments.point_forecasts import lightgbm_overrides

    name = get_dotted(cfg, "robustness.frozen_model", "lgbm_point_frozen")
    for ds in datasets:
        if name not in (get_dotted(cfg, "models") or {}):
            continue
        panel = common.panel(cfg, ds)
        design = common.design_for(cfg, panel)
        overrides = lightgbm_overrides(cfg, ds, panel, design, name)
        model = build_model(cfg, name, ds, overrides)
        run_model(cfg, panel, design, name, common.store(cfg, "benchmark"), ("test",), resume, model=model,
                  event_log=common.event_log(cfg, "robustness"))


def regime_labels(cfg: dict, dataset: str, panel) -> tuple[pd.DataFrame, pd.DataFrame]:
    ecfg = EventConfig(**(get_dotted(cfg, f"robustness.events.{dataset}") or {}))
    scheduled = None
    if dataset == "m5" and panel.calendar is not None:
        scheduled = panel.calendar["has_event"].to_numpy(dtype=bool)
    return label_panel(panel.Y, panel.ids, panel.lengths, ecfg, scheduled)


def run(cfg: dict, datasets: list[str]) -> dict[str, pd.DataFrame]:
    mdir = common.metrics_dir(cfg)
    st = common.store(cfg, "benchmark")
    groups_cfg = get_dotted(cfg, "robustness.model_groups") or {}
    pooled_cells, ratios, counts, recov = [], [], [], []
    for ds in datasets:
        panel = common.panel(cfg, ds)
        labels, shifts = regime_labels(cfg, ds, panel)
        write_parquet(labels, mdir / "regimes" / f"{ds}_labels.parquet")
        write_parquet(shifts if len(shifts) else pd.DataFrame(columns=["series_id", "break_time"]),
                      mdir / "regimes" / f"{ds}_shifts.parquet")
        counts.append(event_counts(labels, shifts, ds))
        table = common.load_design_table(cfg, ds)
        H = int(get_dotted(cfg, f"robustness.horizon.{ds}", max(common.horizons(cfg, ds))))
        all_models = sorted({m for ms in groups_cfg.values() for m in ms})
        records = st.load(ds, [m for m in all_models if m in st.list_models(ds)])
        if records.empty:
            continue
        rh = agg.records_for_horizon(records, table, H)
        if get_dotted(cfg, "evaluation.common_cases", True):
            n_models = rh["model"].nunique()
            cnt = rh.groupby(["series_id", "origin_id"])["model"].nunique()
            keep = cnt[cnt == n_models].index
            rh = rh.set_index(["series_id", "origin_id"]).loc[lambda d: d.index.isin(keep)].reset_index()
        cells = attach_regimes(cell_scaled_errors(rh), labels)
        cells = cells[np.isfinite(cells["scaled_abs_err"])]
        cells["dataset"] = ds
        pooled_cells.append(cells[["dataset", "model", "series_id", "origin_id", "origin_time", "lead", "regime",
                                   "scaled_abs_err", "abs_err", "bias_term"]])
        # per-dataset ratios
        ratios.append(degradation_table(cells, groups_cfg).assign(scope=ds))
        # model recovery after shifts
        if len(shifts):
            normal = cells[cells["regime"] == "normal"].groupby(["model", "series_id"])["scaled_abs_err"].mean()
            baselines = normal.rename("normal_mase").reset_index()
            oe = cells.groupby(["model", "series_id", "origin_time"])["scaled_abs_err"].mean().rename("mean_scaled_err").reset_index()
            mr = model_recovery(oe, shifts, baselines, tuple(get_dotted(cfg, "robustness.recovery_bands", [0.05, 0.10, 0.20])))
            recov.append(mr.assign(dataset=ds))
    out: dict[str, pd.DataFrame] = {}
    if pooled_cells:
        allc = pd.concat(pooled_cells, ignore_index=True)
        write_parquet(allc, mdir / "robustness_cells.parquet")
        pooled = degradation_table(allc, groups_cfg).assign(scope="pooled")
        # Table 5.5: scheduled from M5 only (specific models), shock/shift pooled
        sched_groups = get_dotted(cfg, "robustness.scheduled_model_groups") or groups_cfg
        m5 = allc[allc["dataset"] == "m5"]
        sched = degradation_table(m5, sched_groups, regimes=("scheduled",)) if len(m5) else pd.DataFrame()
        t55 = pooled[["model_group", "shock_ratio", "shift_ratio", "shock_cells", "shift_cells", "normal_cells"]].copy()
        if len(sched):
            t55 = t55.merge(sched[["model_group", "scheduled_ratio", "scheduled_bias", "scheduled_cells"]]
                            .rename(columns={"scheduled_bias": "m5_scheduled_bias_units"}), on="model_group", how="left")
        out["table_5_5"] = t55
        out["degradation_all"] = pd.concat(ratios + [pooled], ignore_index=True)
        write_parquet(out["degradation_all"], mdir / "robustness_degradation.parquet")
        write_parquet(t55, mdir / "robustness_table_5_5.parquet")
    if counts:
        out["event_counts"] = pd.concat(counts, ignore_index=True)
        write_parquet(out["event_counts"], mdir / "robustness_event_counts.parquet")
    if recov:
        r = pd.concat(recov, ignore_index=True)
        group_of = {m: g for g, ms in groups_cfg.items() for m in ms}
        r["model_group"] = r["model"].map(group_of)
        summ = r.groupby(["model_group", "band"]).agg(
            episodes=("first_return_origins", "size"), censored=("censored", "sum"),
            mean_first_return_origins=("first_return_origins", "mean"),
            median_first_return_origins=("first_return_origins", "median")).reset_index()
        out["model_recovery"] = summ
        write_parquet(r, mdir / "robustness_model_recovery_episodes.parquet")
        write_parquet(summ, mdir / "robustness_model_recovery.parquet")
    return out
