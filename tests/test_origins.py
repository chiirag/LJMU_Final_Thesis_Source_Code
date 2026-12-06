import numpy as np
import pandas as pd

from src.data.panel import Panel
from src.evaluation.origins import build_origin_design, final_holdout_design


def _panel(n=5, T=51, lengths=None):
    Y = np.ones((n, T), dtype=np.float32)
    L = np.full(n, T, dtype=np.int32) if lengths is None else np.array(lengths, dtype=np.int32)
    return Panel("p", "M", 12, "nonnegative", np.array([f"s{i}" for i in range(n)]), Y, L)


CAR_PARTS = {"mode": "explicit", "horizons": {3: {"start": 37, "stop": 48}, 6: {"start": 34, "stop": 45},
                                               12: {"start": 32, "stop": 39}},
             "min_train": 12, "validation_count": 3, "validation_step": 1}


def test_car_parts_grid_counts_and_end():
    d = build_origin_design(_panel(), CAR_PARTS, [3, 6, 12])
    test = d.table[d.table["purpose"] == "test"]
    counts = test.groupby("horizon")["origin_time"].nunique().to_dict()
    assert counts == {3: 12, 6: 12, 12: 8}
    assert (test["origin_time"] + test["horizon"]).max() == 51  # all targets end by month 51


def test_validation_precedes_every_test_origin():
    d = build_origin_design(_panel(), CAR_PARTS, [3, 6, 12])
    t = d.table
    first_test = t.loc[t["purpose"] == "test", "origin_time"].min()
    val = t[t["purpose"] == "validation"]
    assert ((val["origin_time"] + val["horizon"]) <= first_test).all()


def test_m5_arithmetic_grid():
    spec = {"mode": "arithmetic", "start": 1577, "step": 28, "count": 12, "min_train": 56}
    p = _panel(n=2, T=1969)
    d = build_origin_design(p, spec, [7, 14, 28], include_validation=False)
    times = sorted(d.table["origin_time"].unique())
    assert times[0] == 1577 and times[-1] == 1577 + 28 * 11 and len(times) == 12
    assert set(d.tasks["h_max"]) == {28}


def test_tail_mode_age_aligned_up_to_count():
    spec = {"mode": "tail", "count": 12, "step": 4, "min_train": 26}
    p = _panel(n=2, T=120, lengths=[120, 60])
    d = build_origin_design(p, spec, [13], include_validation=False)
    per = d.table.groupby("series_idx")["origin_time"].agg(["count", "max"])
    assert per.loc[0, "count"] == 12 and per.loc[0, "max"] == 120 - 13
    assert per.loc[1, "count"] < 12 and (d.table[d.table.series_idx == 1]["origin_time"] >= 26).all()


def test_final_holdout():
    p = _panel(n=3, T=1969)
    d = final_holdout_design(p, 1941, 28)
    assert set(d.table["origin_time"]) == {1941} and len(d.tasks) == 3
