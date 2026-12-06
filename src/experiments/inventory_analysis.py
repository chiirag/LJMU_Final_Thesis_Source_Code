"""Inventory decision analysis (Section 6.2; Table 6.1; Figure 6.1; Figure 6.4 framework).

1. Exact single-cycle newsvendor scenarios specified in configs/evaluation.yaml (analytical)
2. Service-level (cost-ratio) sensitivity for each scenario (analytical)
3. Forecast-based lead-time demand from stored sample paths (empirical, optional): order at
   the critical fractile of path-summed demand vs the median, and the realised single-cycle
   loss against observed cumulative demand; the summed-marginal-quantile contrast shows the
   effect of ignoring dependence along the path
4. The operational model-selection framework (Section 6.4) as a configured decision table
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.economics import inventory as inv
from src.experiments import common
from src.utilities.config import get_dotted
from src.utilities.io import write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.inventory")


def path_based_decisions(cfg: dict) -> pd.DataFrame:
    spec = get_dotted(cfg, "inventory.forecast_based") or {}
    if not spec.get("enabled", False):
        return pd.DataFrame()
    rows = []
    for item in spec.get("cases", []):
        ds, model, L = item["dataset"], item["model"], int(item["lead_time"])
        st = common.store(cfg, "benchmark")
        recs = st.load(ds, [model], columns=["series_id", "origin_id", "lead", "y_true", "sample_row"])
        if recs.empty:
            continue
        for oid in sorted(recs["origin_id"].unique()):
            z = st.load_samples(ds, model, int(oid))
            if z is None:
                continue
            S = z["samples"]
            r = recs[(recs["origin_id"] == oid) & (recs["lead"] <= L)]
            realised = r.pivot_table(index="sample_row", columns="lead", values="y_true").sort_index()
            if realised.shape[1] < L:
                continue
            rows_idx = realised.index.to_numpy(dtype=int)
            real_sum = realised.to_numpy().sum(axis=1)
            ok = np.isfinite(real_sum)
            for cu, co in item.get("costs", [[9, 1]]):
                tau = cu / (cu + co)
                q_path = inv.order_quantity_from_paths(S[rows_idx], L, cu, co)
                ltd = inv.lead_time_demand_from_paths(S[rows_idx], L)
                q_med = np.quantile(ltd, 0.5, axis=1, method="inverted_cdf")
                q_marg = inv.summed_marginal_quantile(S[rows_idx], L, tau)
                for label, q in (("critical_fractile_paths", q_path), ("median_paths", q_med),
                                 ("summed_marginal_quantiles", q_marg)):
                    loss = inv.realised_decision_loss(q[ok], real_sum[ok], cu, co)
                    rows.append({"dataset": ds, "model": model, "origin_id": int(oid), "lead_time": L, "cu": cu, "co": co,
                                 "policy": label, "mean_loss": float(loss.mean()),
                                 "cycle_service": float(np.mean(real_sum[ok] <= q[ok]) * 100), "cases": int(ok.sum())})
    return pd.DataFrame(rows)


def selection_framework(cfg: dict) -> pd.DataFrame:
    return pd.DataFrame(get_dotted(cfg, "inventory.selection_framework") or [])


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    spec = get_dotted(cfg, "inventory.scenarios")
    out = {"table_6_1": inv.table_6_1(spec), "figure_6_1": inv.figure_6_1_data(spec)}
    sens = []
    for name, d, cu, co in inv.scenarios_from_config(spec):
        s = inv.service_level_sensitivity(d, [float(x) for x in get_dotted(cfg, "inventory.cost_ratios", [1, 3, 9, 19, 49])], co)
        sens.append(s.assign(category=name))
    out["service_level_sensitivity"] = pd.concat(sens, ignore_index=True)
    out["forecast_based"] = path_based_decisions(cfg)
    out["figure_6_4"] = selection_framework(cfg)
    mdir = common.metrics_dir(cfg) / "inventory"
    for k, df in out.items():
        if len(df):
            write_parquet(df, mdir / f"{k}.parquet")
    return out
