"""Four-period moving-average recovery control (Sections 4.4, 5.3; Table 5.7; Figure 5.5).

Each panel contributes at most 512 series drawn uniformly without replacement by a freshly
initialised NumPy generator (seed 20261204). Calendar units stay separate (days, weeks,
months). The analysis concerns a one-step rolling-mean control, not the foundation models.
"""
from __future__ import annotations

import pandas as pd

from src.evaluation.recovery import SpikeConfig, cumulative_return, recovery_summary, run_ma_recovery
from src.experiments import common
from src.utilities.config import get_dotted
from src.utilities.io import write_parquet

UNITS = {"m5": "days", "dominick": "weeks", "car_parts": "months"}


def run(cfg: dict, datasets: list[str]) -> dict[str, pd.DataFrame]:
    rc = get_dotted(cfg, "recovery") or {}
    scfg = SpikeConfig(**(rc.get("spike") or {}))
    mdir = common.metrics_dir(cfg) / "recovery"
    rows, curves, episodes_all = [], [], []
    for ds in datasets:
        panel = common.panel(cfg, ds, purpose="profile")
        Y = panel.Y
        if ds == "m5":
            Y = Y[:, : int(rc.get("m5_last_day", 1941))]
        eps, sample = run_ma_recovery(Y, panel.ids, panel.lengths if ds != "m5" else
                                      (panel.lengths * 0 + Y.shape[1]), int(rc.get("n_series", 512)),
                                      int(rc.get("seed", 20261204)), scfg)
        summ = recovery_summary(eps, scfg.follow_up)
        rows.append({"dataset": ds, "unit": UNITS[ds], "sampled_series": len(sample), **summ})
        curves.append(cumulative_return(eps, scfg.follow_up).assign(dataset=ds))
        episodes_all.append(eps.assign(dataset=ds))
        write_parquet(pd.DataFrame({"series_id": panel.ids[sample]}), mdir / f"{ds}_sampled_series.parquet")
    t57 = pd.DataFrame(rows)
    cur = pd.concat(curves, ignore_index=True)
    write_parquet(t57, mdir / "table_5_7.parquet")
    write_parquet(cur, mdir / "cumulative_return.parquet")
    write_parquet(pd.concat(episodes_all, ignore_index=True), mdir / "episodes.parquet")
    return {"table_5_7": t57, "cumulative": cur}
