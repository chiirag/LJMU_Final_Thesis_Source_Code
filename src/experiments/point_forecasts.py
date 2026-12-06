"""RQ1 - forecast generation and point evaluation (Sections 5.1-5.2, Appendix H).

Generation
    * benchmark models on the rolling-origin grids (Table 3.3)
    * control models (M5 simple controls on the final holdout; Car Parts zero/naive/seasonal
      naive/Croston/SBA/TSB on the control grid)
    * the separate M5 final holdout (cutoff 1,941 -> days 1,942-1,969)
    * optional chronological LightGBM tuning and Lag-Llama context selection beforehand

Evaluation (recomputed from stored records only)
    MAE, RMSE, MASE, RMSSE, sMAPE, bias, M5 WRMSSE per cutoff, completion/eligibility rates,
    aggregation by dataset/model/horizon/origin/lead/demand class/hierarchy level,
    primary-fit-only diagnostics, both Car Parts scoring masks, Chronos size comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.hierarchy import build_m5_hierarchy
from src.evaluation import aggregation as agg
from src.evaluation.backtest import run_model
from src.evaluation.intermittency import classify_prefix
from src.evaluation.m5_wrmsse import wrmsse_from_records
from src.experiments import common
from src.models.registry import build_model, model_config
from src.utilities.config import get_dotted
from src.utilities.io import read_json, write_json, write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.point")


# ====================================================================== preparation steps
def lightgbm_overrides(cfg: dict, dataset: str, panel, design, model_name: str) -> dict:
    """Tuned hyperparameters (if tuning enabled) for a LightGBM model; cached on disk."""
    tcfg = get_dotted(cfg, f"lightgbm_tuning.{dataset}", {}) or {}
    if not tcfg.get("enabled", False):
        return {}
    path = common.metrics_dir(cfg) / "tuning" / f"lightgbm_{dataset}.json"
    if path.exists():
        res = read_json(path)
    else:
        from src.models.lightgbm_models import tune

        mc = model_config(cfg, "lgbm_point", dataset)
        H = max(common.horizons(cfg, dataset))
        val = design.table[(design.table["purpose"] == "validation") & (design.table["horizon"] == H)]
        slots = []
        for _, g in val.groupby("origin_index"):
            v = np.full(panel.n_series, -1)
            v[g["series_idx"].to_numpy()] = g["origin_time"].to_numpy()
            slots.append(v)
        best, table = tune(panel, slots, H, mc["features"], mc["lgb_params"], tcfg.get("search", "grid"),
                           tcfg.get("n_candidates"), tcfg.get("max_rounds", 2000), tcfg.get("early_stopping", 100),
                           mc.get("train_origins", 27), mc.get("train_origin_step", 14),
                           tcfg.get("series_fraction", 1.0), int(get_dotted(cfg, "experiment.seed", 0)))
        res = {"best": best, "table": table.drop(columns=["per_slot_scores"]).to_dict(orient="records")}
        write_json(res, path)
    best = dict(res["best"])
    rounds = best.pop("num_boost_round")
    return {"lgb_params": best, "num_boost_round": rounds}


def lag_llama_context(cfg: dict, dataset: str, panel, design) -> int:
    from src.models.lagllama_adapter import CONTEXT_CAPS

    mc = model_config(cfg, "lag_llama", dataset)
    if mc.get("context_length"):
        return int(mc["context_length"])
    if mc.get("context_selection", "validate") == "cap":
        return CONTEXT_CAPS[panel.freq]
    path = common.metrics_dir(cfg) / "context_selection" / f"lag_llama_{dataset}.json"
    if path.exists():
        return int(read_json(path)["selected"])
    from src.experiments.context_selection import select_lag_llama_context

    return select_lag_llama_context(cfg, dataset, panel, design, path)


# ====================================================================== generation
def generate(cfg: dict, datasets: list[str], models: list[str] | None = None, resume: bool = True,
             controls: bool = True, final_holdout: bool = True) -> None:
    for ds in datasets:
        panel = common.panel(cfg, ds)
        design = common.design_for(cfg, panel)
        common.save_design(cfg, design)
        st = common.store(cfg, "benchmark")
        ev = common.event_log(cfg, "point_forecasts")
        for name in common.models_for(cfg, ds, models):
            fam = model_config(cfg, name, ds)["family"]
            overrides = {}
            if fam == "lightgbm":
                overrides = lightgbm_overrides(cfg, ds, panel, design, name)
            if fam == "lag_llama":
                overrides = {"context_length": lag_llama_context(cfg, ds, panel, design)}
            model = build_model(cfg, name, ds, overrides)
            log.info("Generating %s on %s", name, ds)
            run_model(cfg, panel, design, name, st, ("test",), resume, model=model, event_log=ev)
        if controls and not models:
            ctrl_design = design
            for name in common.models_for(cfg, ds, kind="controls"):
                if ds == "m5":
                    continue  # M5 controls are evaluated on the final holdout (Table 5.2)
                run_model(cfg, panel, ctrl_design, name, st, ("test",), resume, event_log=ev)
        if final_holdout:
            hd = common.holdout_design(cfg, panel)
            if hd is not None:
                common.save_design(cfg, hd, "final_holdout")
                hst = common.store(cfg, "final_holdout")
                names = list(get_dotted(cfg, f"experiment.final_holdout_models.{ds}", []) or [])
                if get_dotted(cfg, "experiment.exclude_lagllama", False):
                    names = [n for n in names if model_config(cfg, n, ds)["family"] != "lag_llama"]
                if controls:
                    names += list(get_dotted(cfg, f"experiment.control_models.{ds}", []) or [])
                if models:
                    names = [n for n in names if n in models]
                for name in names:
                    fam = model_config(cfg, name, ds)["family"]
                    overrides = lightgbm_overrides(cfg, ds, panel, design, name) if fam == "lightgbm" else {}
                    if fam == "lag_llama":
                        overrides = {"context_length": lag_llama_context(cfg, ds, panel, design)}
                    model = build_model(cfg, name, ds, overrides)
                    run_model(cfg, panel, hd, name, hst, ("final_holdout",), resume, model=model, event_log=ev)


# ====================================================================== evaluation
def _demand_classes(cfg: dict, panel, design_table: pd.DataFrame) -> pd.DataFrame:
    """Demand class per series from the prefix before its earliest test origin (no test data)."""
    first = design_table[design_table["purpose"] == "test"].groupby("series_idx")["origin_time"].min()
    rows = []
    for i, t in first.items():
        cls = classify_prefix(panel.Y[i, :t]) if panel.support == "nonnegative" else "signed_target"
        rows.append((panel.ids[i], cls))
    return pd.DataFrame(rows, columns=["series_id", "demand_class"])


def _wrmsse(cfg: dict, panel, records: pd.DataFrame, horizons: list[int], design_table: pd.DataFrame | None) -> pd.DataFrame:
    hier = build_m5_hierarchy(panel.meta, validate=panel.n_series == 30490)
    rule = get_dotted(cfg, "evaluation.wrmsse.undefined_scale", "drop_and_renormalise")
    cache: dict = {}
    out = []
    for model, r in records.groupby("model"):
        for H in horizons:
            rr = agg.records_for_horizon(r, design_table, H, purpose=design_table["purpose"].iloc[0]) if design_table is not None else r
            res = wrmsse_from_records(hier, rr, panel.Y, panel.prices, panel.ids, H, rule, True, cache)
            res["model"] = model
            res["horizon"] = H
            out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def evaluate(cfg: dict, datasets: list[str], experiment: str = "benchmark") -> dict[str, pd.DataFrame]:
    mdir = common.metrics_dir(cfg)
    st = common.store(cfg, experiment)
    all_scores, all_wrmsse, all_controls, all_leads, all_classes, all_primary = [], [], [], [], [], []
    for ds in datasets:
        panel = common.panel(cfg, ds)
        tag = "final_holdout" if experiment == "final_holdout" else "benchmark"
        try:
            table = common.load_design_table(cfg, ds, tag)
        except FileNotFoundError:
            log.warning("No %s design stored for %s; skipping", tag, ds)
            continue
        purpose = "final_holdout" if experiment == "final_holdout" else "test"
        table = table[table["purpose"] == purpose]
        records = st.load(ds)
        if records.empty:
            continue
        hs = sorted(table["horizon"].unique().tolist())
        bench_models = [m for m in common.models_for(cfg, ds) if m in set(records["model"])]
        ctrl_models = [m for m in common.models_for(cfg, ds, kind="controls") if m in set(records["model"])]
        if experiment == "final_holdout":
            bench_models = sorted(set(records["model"]) - set(ctrl_models))
        masks = [None] + (["y_observed"] if ds == "car_parts" else [])
        common_flag = bool(get_dotted(cfg, "evaluation.common_cases", True))
        weighting = get_dotted(cfg, "evaluation.case_weighting", "case")
        for mask in masks:
            for group_name, models in (("benchmark", bench_models), ("controls", ctrl_models)):
                if not models:
                    continue
                r = records[records["model"].isin(models)]
                r_purpose = r.copy()
                if experiment == "final_holdout":
                    r_purpose = r_purpose  # design table already restricted to the holdout cases
                scores, cases = agg.point_scores(r_purpose, table.assign(purpose="test"), hs, models, mask, common_flag, weighting)
                scores["dataset"], scores["mask"], scores["group"], scores["experiment"] = ds, mask or "all_targets", group_name, experiment
                (all_scores if group_name == "benchmark" else all_controls).append(scores)
                write_parquet(cases.assign(mask=mask or "all_targets"),
                              mdir / "cases" / f"{experiment}_{ds}_{group_name}_{mask or 'all'}.parquet")
                if mask is None and group_name == "benchmark":
                    by_origin = cases.groupby(["model", "horizon", "origin_id"]).agg(
                        mase=("mase", "mean"), mae=("mae", "mean")).reset_index()
                    write_parquet(by_origin.assign(dataset=ds), mdir / "by_origin" / f"{experiment}_{ds}.parquet")
                    classes = _demand_classes(cfg, panel, table)
                    bg = agg.by_group(cases, classes, group_col="demand_class")
                    all_classes.append(bg.assign(dataset=ds))
                    # primary-fit-only diagnostic (local models that fell back are excluded)
                    fb = r.groupby(["model", "series_id", "origin_id"])["fallback"].first().reset_index()
                    prim = cases.merge(fb, on=["model", "series_id", "origin_id"])
                    prim = prim[prim["fallback"] == "none"]
                    ps = agg.aggregate_cases(prim)
                    rates = fb.assign(primary=fb["fallback"] == "none").groupby("model")["primary"].mean()
                    ps["primary_fit_rate"] = ps["model"].map(rates)
                    all_primary.append(ps.assign(dataset=ds, experiment=experiment))
        lp = agg.lead_profile(records)
        all_leads.append(lp.assign(dataset=ds, experiment=experiment))
        if ds == "m5" and panel.prices is not None:
            w = _wrmsse(cfg, panel, records[records["model"].isin(bench_models + ctrl_models)], hs, table)
            if len(w):
                all_wrmsse.append(w.assign(dataset=ds, experiment=experiment))
    out = {}
    for name, frames in (("point_scores", all_scores), ("control_scores", all_controls), ("lead_profile", all_leads),
                         ("demand_class_scores", all_classes), ("primary_fit_scores", all_primary),
                         ("wrmsse_by_cutoff", all_wrmsse)):
        if frames:
            df = pd.concat(frames, ignore_index=True)
            write_parquet(df, mdir / f"{experiment}_{name}.parquet")
            out[name] = df
    if "wrmsse_by_cutoff" in out:
        w = out["wrmsse_by_cutoff"]
        summ = w.groupby(["dataset", "model", "horizon"]).agg(
            wrmsse=("wrmsse", "mean"), n_cutoffs=("wrmsse", "count"), complete_cutoffs=("complete", "sum"),
            affected_weight_max=("affected_weight", "max")).reset_index()
        write_parquet(summ, mdir / f"{experiment}_wrmsse_summary.parquet")
        out["wrmsse_summary"] = summ
    return out


def chronos_size_table(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Figure 5.2 input: longest-horizon MASE by Chronos checkpoint with nominal parameters."""
    from src.data.sources import MODEL_CHECKPOINTS

    rows = []
    for ds, hs in (get_dotted(cfg, "evaluation.horizons") or {}).items():
        H = max(int(h) for h in hs)
        sel = scores[(scores["dataset"] == ds) & (scores["horizon"] == H) & (scores["mask"] == "all_targets")]
        for m in ("chronos_mini", "chronos_small", "chronos_base", "chronos_large"):
            v = sel.loc[sel["model"] == m, "mase"]
            if len(v):
                rows.append({"dataset": ds, "horizon": H, "model": m,
                             "nominal_params": MODEL_CHECKPOINTS[m]["nominal_params"], "mase": float(v.iloc[0])})
    return pd.DataFrame(rows)
