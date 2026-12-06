"""Structural validation of the processed panels against the dissertation's specifications."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.panel import Panel


@dataclass
class ValidationReport:
    dataset: str
    checks: list[dict] = field(default_factory=list)

    def add(self, name: str, passed: bool, observed, expected, severity: str = "error") -> None:
        self.checks.append({"dataset": self.dataset, "check": name, "passed": bool(passed),
                            "observed": observed, "expected": expected, "severity": severity})

    @property
    def ok(self) -> bool:
        return all(c["passed"] or c["severity"] != "error" for c in self.checks)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)


def validate_m5(panel: Panel) -> ValidationReport:
    r = ValidationReport("m5")
    r.add("bottom series", panel.n_series == 30490, panel.n_series, 30490)
    train = panel.Y[:, :1941]
    r.add("training days present", not np.isnan(train).any(), int(np.isnan(train).sum()), 0)
    r.add("training cells", train.size == 59_181_090, int(train.size), 59_181_090)
    r.add("non-negative sales", bool(np.nanmin(train) >= 0), float(np.nanmin(train)), ">= 0")
    hold = panel.Y[:, 1941:1969]
    r.add("final holdout available", not np.isnan(hold).any(), int(np.isnan(hold).sum()), 0, severity="warning")
    r.add("calendar covers 1969 days", panel.calendar is not None and len(panel.calendar) >= 1969,
          None if panel.calendar is None else len(panel.calendar), 1969)
    if panel.calendar is not None:
        days = panel.calendar["day"].to_numpy()
        r.add("calendar contiguous", bool(np.all(np.diff(days) == 1)), "diff==1", "diff==1")
        r.add("calendar dates contiguous", bool((panel.calendar["date"].diff().dropna() == pd.Timedelta(days=1)).all()),
              "1 day", "1 day")
    for col, expected in (("store_id", 10), ("state_id", 3), ("cat_id", 3), ("dept_id", 7), ("item_id", 3049)):
        nunique = panel.meta[col].nunique()
        r.add(f"distinct {col}", nunique == expected, int(nunique), expected)
    if panel.prices is not None:
        listed = ~np.isnan(panel.prices[:, :1941])
        sold_unlisted = int(((train > 0) & ~listed).sum())
        r.add("no sales on unlisted days", sold_unlisted == 0, sold_unlisted, 0, severity="warning")
    return r


def validate_dominick(panel: Panel) -> ValidationReport:
    r = ValidationReport("dominick")
    r.add("series (approx. 115,704)", panel.n_series == 115704, panel.n_series, 115704, severity="warning")
    r.add("min length", int(panel.lengths.min()) >= 28, int(panel.lengths.min()), ">= 28", severity="warning")
    r.add("max length", int(panel.lengths.max()) <= 393, int(panel.lengths.max()), "<= 393", severity="warning")
    r.add("contains negative profits", bool(np.nanmin(panel.Y) < 0), float(np.nanmin(panel.Y)), "< 0", severity="warning")
    r.add("unique identifiers", len(set(panel.ids)) == panel.n_series, len(set(panel.ids)), panel.n_series)
    return r


def validate_car_parts(panel: Panel, original: np.ndarray | None = None) -> ValidationReport:
    r = ValidationReport("car_parts")
    r.add("series", panel.n_series == 2674, panel.n_series, 2674)
    r.add("observations per series", panel.T == 51, panel.T, 51)
    r.add("filled release complete", not np.isnan(panel.Y).any(), int(np.isnan(panel.Y).sum()), 0)
    if panel.observed is not None:
        r.add("missing cells in original release", int((~panel.observed).sum()) > 0, int((~panel.observed).sum()),
              "> 0 (dissertation reports 6,122)", severity="warning")
    if original is not None:
        refill = np.where(np.isnan(original), 0.0, original)
        agree = bool(np.array_equal(refill.astype(np.float64), panel.Y.astype(np.float64)))
        r.add("zero-filling original reproduces filled release", agree, agree, True)
    return r
