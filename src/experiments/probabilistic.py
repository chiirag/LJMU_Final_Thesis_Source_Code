"""RQ3 - probabilistic evaluation (Section 5.4, Tables 5.8-5.9, Figures 5.6-5.7).

All scores are recomputed from stored records on the common nine-quantile grid:
WIS (checked against twice the mean pinball loss), pinball loss per level, central-interval
coverage and mean width (50/80/90/95%), reliability (P(y <= q_tau)), quantile-crossing rates
before rearrangement, and CRPS computed from samples or full distributions only. The
WIS-to-CRPS ratio is reported as a diagnostic, never used to derive CRPS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import aggregation as agg
from src.evaluation.backtest import run_model
from src.evaluation.probabilistic import (CENTRAL_ALPHAS, crossing_rate, mean_pinball_x2, pinball,
                                          quantile_hit_rates, wis)
from src.experiments import common
from src.utilities.config import get_dotted
from src.utilities.forecast_store import QUANTILE_COLUMNS, QUANTILE_LEVELS, qcol
from src.utilities.io import write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.probabilistic")


def generate_controls(cfg: dict, resume: bool = True) -> None:
    """Empirical training-prefix distribution control (Car Parts by default)."""
    for ds in get_dotted(cfg, "experiment.empirical_control_datasets", ["car_parts"]) or []:
        panel = common.panel(cfg, ds)
        design = common.design_for(cfg, panel)
        common.save_design(cfg, design)
        run_model(cfg, panel, design, "empirical_prefix", common.store(cfg, "benchmark"), ("test",), resume,
                  event_log=common.event_log(cfg, "probabilistic"))


def score_records(r: pd.DataFrame) -> dict:
    y = r["y_true"].to_numpy(dtype=float)
    Q = r[QUANTILE_COLUMNS].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(Q).all(axis=1)
    y, Q = y[ok], Q[ok]
    out = {"n_cells": int(ok.sum())}
    if not ok.any():
        return out
    w = wis(y, Q)
    out["wis"] = float(w.mean())
    out["wis_check_pinball"] = float(mean_pinball_x2(y, Q).mean())
    lv = list(QUANTILE_LEVELS)
    for a in CENTRAL_ALPHAS:
        lo, hi = Q[:, lv.index(round(a / 2, 3))], Q[:, lv.index(round(1 - a / 2, 3))]
        nom = int(round(100 * (1 - a)))
        out[f"cov_{nom}"] = float(np.mean((y >= lo) & (y <= hi)) * 100)
        out[f"width_{nom}"] = float(np.mean(hi - lo))
    for k, t in enumerate(lv):
        out[f"pinball_{t:.3f}"] = float(pinball(y, Q[:, k], t).mean())
    hits = quantile_hit_rates(y, Q)
    for k, t in enumerate(lv):
        out[f"hit_{t:.3f}"] = float(hits[k])
    crps = r["crps_cell"].to_numpy(dtype=float)[ok]
    if np.isfinite(crps).all() and len(crps):
        out["crps"] = float(crps.mean())
        out["crps_method"] = str(r["crps_method"].iloc[0])
        out["wis_crps_ratio"] = out["wis"] / out["crps"] if out["crps"] > 0 else np.nan
    else:
        out["crps"], out["crps_method"], out["wis_crps_ratio"] = np.nan, "unavailable", np.nan
    raw_cols = [c.replace("q_", "qraw_") for c in QUANTILE_COLUMNS]
    if all(c in r.columns for c in raw_cols):
        R = r.loc[ok, raw_cols].to_numpy(dtype=float) if ok.sum() == len(r) else r[raw_cols].to_numpy(dtype=float)[ok]
        fin = np.isfinite(R).all(axis=1)
        out["crossing_rate_raw"] = crossing_rate(R[fin]) if fin.any() else 0.0
    else:
        out["crossing_rate_raw"] = crossing_rate(Q)
    return out


def evaluate(cfg: dict, datasets: list[str], experiment: str = "benchmark", all_horizons: bool = True) -> pd.DataFrame:
    mdir = common.metrics_dir(cfg)
    st = common.store(cfg, experiment)
    rows, origin_rows = [], []
    for ds in datasets:
        try:
            table = common.load_design_table(cfg, ds, "final_holdout" if experiment == "final_holdout" else "benchmark")
        except FileNotFoundError:
            continue
        purpose = "final_holdout" if experiment == "final_holdout" else "test"
        table = table[table["purpose"] == purpose].assign(purpose="test")
        records = st.load(ds)
        if records.empty:
            continue
        records = records[np.isfinite(records[QUANTILE_COLUMNS]).all(axis=1)]
        hs = sorted(table["horizon"].unique())
        hs = hs if all_horizons else [max(hs)]
        masks = [None] + (["y_observed"] if ds == "car_parts" else [])
        for H in hs:
            rh = agg.records_for_horizon(records, table, H)
            prob_models = sorted(rh["model"].unique())
            groups = {"benchmark": [m for m in prob_models if m != "empirical_prefix"], "control": ["empirical_prefix"]}
            for gname, models in groups.items():
                models = [m for m in models if m in prob_models]
                if not models:
                    continue
                g = rh[rh["model"].isin(models)]
                if get_dotted(cfg, "evaluation.common_cases", True) and len(models) > 1:
                    cnt = g.groupby(["series_id", "origin_id"])["model"].nunique()
                    keep = cnt[cnt == len(models)].index
                    g = g.set_index(["series_id", "origin_id"]).loc[lambda d: d.index.isin(keep)].reset_index()
                for mask in masks:
                    gm = g if mask is None else g[g[mask].fillna(False).astype(bool)]
                    for model, rm in gm.groupby("model"):
                        rows.append({"dataset": ds, "horizon": H, "model": model, "group": gname,
                                     "mask": mask or "all_targets", "experiment": experiment, **score_records(rm)})
                    if mask is None:
                        for (model, oid), ro in gm.groupby(["model", "origin_id"]):
                            s = score_records(ro)
                            origin_rows.append({"dataset": ds, "horizon": H, "model": model, "origin_id": oid,
                                                "wis": s.get("wis"), "cov_95": s.get("cov_95"), "crps": s.get("crps")})
    df = pd.DataFrame(rows)
    if len(df):
        write_parquet(df, mdir / f"{experiment}_probabilistic_scores.parquet")
    if origin_rows:
        write_parquet(pd.DataFrame(origin_rows), mdir / f"{experiment}_probabilistic_by_origin.parquet")
    return df


def wis_crps_ratios(prob: pd.DataFrame) -> pd.DataFrame:
    """Figure 5.7 input: ratio per model-dataset at the longest horizon (full-distribution models only)."""
    longest = prob.groupby("dataset")["horizon"].transform("max")
    sel = prob[(prob["horizon"] == longest) & (prob["mask"] == "all_targets") & np.isfinite(prob["wis_crps_ratio"])]
    return sel[["dataset", "model", "wis", "crps", "wis_crps_ratio", "crps_method"]].reset_index(drop=True)
