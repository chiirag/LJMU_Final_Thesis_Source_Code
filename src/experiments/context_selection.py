"""Lag-Llama context-length validation (Section 3.3, Table E.1; Appendix C.1 matched sweep).

The requested-context grid {32, 64, 128, 256} is filtered by the dataset cap (daily 256,
weekly 128, monthly 32). Every admissible cap is evaluated on the *same* validation series
and origins (which precede every test origin); the cap with the lowest mean MASE is selected
and fixed before test forecasting. Usable history and lag requirements are recorded per cap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.backtest import assemble_records
from src.evaluation.metrics import case_metrics
from src.evaluation.scaling import compute_task_scales
from src.models.lagllama_adapter import CONTEXT_CAPS
from src.models.registry import build_model, model_config
from src.utilities.io import write_json
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.context")


def context_sweep(cfg: dict, dataset: str, panel, design, model_name: str = "lag_llama",
                  purpose: str = "validation") -> pd.DataFrame:
    mc = model_config(cfg, model_name, dataset)
    grid = [int(c) for c in mc.get("context_grid", [32, 64, 128, 256]) if int(c) <= CONTEXT_CAPS[panel.freq]]
    tasks_all = design.tasks[design.tasks["purpose"].str.contains(purpose)]
    model = build_model(cfg, model_name, dataset)
    rows = []
    for c in grid:
        for g, tasks in tasks_all.groupby("task_group"):
            tasks = tasks.sort_values("series_idx").reset_index(drop=True)
            H = int(tasks["h_max"].max())
            view = panel.history_view(tasks["series_idx"].to_numpy(), tasks["origin_time"].to_numpy())
            out = model.forecast_with_context(view, H, c)
            scales = compute_task_scales(panel, tasks)
            rec = assemble_records(panel, tasks, out, H, model, scales, {"feature_arm": f"context_{c}"})
            cm = case_metrics(rec, H)
            rows.append({"context_cap": c, "task_group": int(g), "mase": cm.loc[cm["mase_eligible"].astype(bool), "mase"].mean(),
                         "mae": cm["mae"].mean(), "cases": len(cm),
                         "mean_observed_context": float(np.mean(out.context_length)),
                         "share_short_history": float(np.mean([f == "short_history_padded" for f in out.fallback])),
                         "max_lag": out.meta.get("max_lag"),
                         "mean_lag_observations": float(np.mean(out.meta.get("lag_observations_available", [np.nan])))})
    return pd.DataFrame(rows)


def select_lag_llama_context(cfg: dict, dataset: str, panel, design, path: Path) -> int:
    sweep = context_sweep(cfg, dataset, panel, design)
    summary = sweep.groupby("context_cap").agg(mase=("mase", "mean"), cases=("cases", "sum")).reset_index()
    selected = int(summary.sort_values(["mase", "context_cap"]).iloc[0]["context_cap"])
    path.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(path.with_suffix(".sweep.csv"), index=False)
    write_json({"dataset": dataset, "selected": selected, "summary": summary.to_dict(orient="records")}, path)
    log.info("Lag-Llama context on %s selected by validation: %d", dataset, selected)
    return selected
