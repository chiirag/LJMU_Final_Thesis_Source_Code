"""Paired loss ledgers (Appendix F.1).

* enforce uniqueness on (model, series, origin, lead, functional)
* keep failures in a coverage ledger before the inner join for a score
* a model's fallback output belongs to the deployable system and stays in the ledger
* scale eligibility is decided from the prefix alone (stored ``mase_eligible``)
* loss differences are formed on matched rows before averaging
* equal-series effects average origins within series first; portfolio effects form the
  common-origin portfolio score before differencing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["series_id", "origin_id", "lead"]


def coverage_ledger(records: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    r = records[records["model"].isin(models)]
    led = r.assign(produced=np.isfinite(r["point"])).groupby(["model"]).agg(
        rows=("point", "size"), produced=("produced", "sum"),
        fallbacks=("fallback", lambda s: int((s != "none").sum()))).reset_index()
    return led


def paired_losses(records: pd.DataFrame, model_a: str, model_b: str, loss: str = "scaled_abs") -> pd.DataFrame:
    r = records[records["model"].isin([model_a, model_b])].copy()
    dup = r.duplicated(["model", *KEYS, "point_functional"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate forecast rows violate ledger uniqueness")
    r = r[np.isfinite(r["y_true"]) & np.isfinite(r["point"])]
    if loss == "scaled_abs":
        r = r[r["mase_eligible"].astype(bool)]
        r["loss"] = (r["y_true"] - r["point"]).abs() / r["scale_mase"]
    elif loss == "abs":
        r["loss"] = (r["y_true"] - r["point"]).abs()
    elif loss == "sq":
        r["loss"] = (r["y_true"] - r["point"]) ** 2
    else:
        raise ValueError(loss)
    a = r[r["model"] == model_a].set_index(KEYS)["loss"]
    b = r[r["model"] == model_b].set_index(KEYS)["loss"]
    j = pd.concat([a.rename("loss_a"), b.rename("loss_b")], axis=1, join="inner").reset_index()
    j["diff"] = j["loss_a"] - j["loss_b"]
    extra = r[r["model"] == model_a][KEYS + ["origin_time"]].drop_duplicates(KEYS)
    return j.merge(extra, on=KEYS, how="left")


def case_level(paired: pd.DataFrame) -> pd.DataFrame:
    """Average over leads within each series-origin case (MASE-style case losses)."""
    return paired.groupby(["series_id", "origin_id", "origin_time"], as_index=False)[["loss_a", "loss_b", "diff"]].mean()


def origin_sequence(cases: pd.DataFrame) -> pd.DataFrame:
    """Ordered sequence of origin-level mean differences (input to block bootstrap / DM)."""
    return cases.groupby("origin_time", as_index=False)[["loss_a", "loss_b", "diff"]].mean().sort_values("origin_time")


def equal_series_effect(cases: pd.DataFrame) -> float:
    s = cases.groupby("series_id")[["loss_a", "loss_b"]].mean()
    return float(s["loss_a"].mean() - s["loss_b"].mean())
