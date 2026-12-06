"""Optional statistical evaluation driver (disabled unless ``statistics.enabled``)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.aggregation import records_for_horizon
from src.evaluation.metrics import materiality, relative_improvement
from src.experiments import common
from src.statistics import bootstrap as bs
from src.statistics import pairing
from src.statistics.tests import diebold_mariano, holm, overlap_bandwidth
from src.utilities.config import get_dotted
from src.utilities.io import write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("statistics.runner")


def run(cfg: dict, force: bool = False) -> pd.DataFrame:
    sc = get_dotted(cfg, "statistics") or {}
    if not sc.get("enabled", False) and not force:
        log.info("statistics.enabled is false: dependence-aware tests skipped (descriptive comparisons only)")
        return pd.DataFrame()
    st = common.store(cfg, "benchmark")
    rows = []
    for comp in sc.get("comparisons", []):
        ds, H = comp["dataset"], int(comp["horizon"])
        table = common.load_design_table(cfg, ds)
        recs = records_for_horizon(st.load(ds, [comp["model_a"], comp["model_b"]]), table, H)
        paired = pairing.paired_losses(recs, comp["model_a"], comp["model_b"], comp.get("loss", "scaled_abs"))
        cases = pairing.case_level(paired)
        seq = pairing.origin_sequence(cases)
        spacing = int(comp.get("origin_spacing", get_dotted(cfg, f"evaluation.origins.{ds}.step", 1) or 1))
        lag = overlap_bandwidth(H, spacing, len(seq))
        dm = diebold_mariano(seq["diff"].to_numpy(), lag, hln=bool(comp.get("hln_justified", False)), h=H)
        n_boot, seed = int(sc.get("n_boot", 2000)), int(sc.get("seed", 20261204))
        series_ci = bs.cluster_bootstrap(cases, "series_id", bs.relative_gain, n_boot, seed)
        block = bs.block_bootstrap(seq["diff"].to_numpy(), int(sc.get("block_length", 2)), n_boot, seed)
        stationary = bs.block_bootstrap(seq["diff"].to_numpy(), int(sc.get("block_length", 2)), n_boot, seed, stationary=True)
        store_ci = {}
        if ds == "m5":
            panel = common.panel(cfg, ds)
            store_of = dict(zip(panel.ids, panel.meta["store_id"]))
            store_ci = bs.cluster_bootstrap(cases.assign(store_id=cases["series_id"].map(store_of)), "store_id",
                                            bs.relative_gain, n_boot, seed)
        gain = relative_improvement(cases["loss_a"].mean(), cases["loss_b"].mean())
        rows.append({
            **comp, "cases": len(cases), "origins": len(seq), "mean_loss_a": cases["loss_a"].mean(),
            "mean_loss_b": cases["loss_b"].mean(), "mean_diff": cases["diff"].mean(),
            "median_paired_diff": cases["diff"].median(), "relative_gain_pct": gain,
            "material_5pct": materiality(gain), "equal_series_effect": pairing.equal_series_effect(cases),
            "series_ci_lower": series_ci["lower"], "series_ci_upper": series_ci["upper"],
            "store_ci_lower": store_ci.get("lower"), "store_ci_upper": store_ci.get("upper"),
            "block_ci_lower": block["lower"], "block_ci_upper": block["upper"], "block_note": block.get("note", ""),
            "stationary_ci_lower": stationary["lower"], "stationary_ci_upper": stationary["upper"],
            "dm_statistic": dm["statistic"], "dm_p": dm["p_value"], "dm_lag": dm["lag"], "dm_hln": dm.get("hln"),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["dm_p_holm"] = holm(df["dm_p"].fillna(1.0).tolist())
        write_parquet(df, common.metrics_dir(cfg) / "statistical_tests.parquet")
    return df
