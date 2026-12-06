"""Synthetic fixtures for unit tests only - never substitutes for the benchmark datasets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.panel import Panel  # noqa: E402


@pytest.fixture
def ramp_panel() -> Panel:
    """Series i = 1..80 (+ i*100) used for the Section 4.5 boundary checks."""
    T = 80
    Y = np.vstack([np.arange(1, T + 1, dtype=np.float32) + 100 * i for i in range(3)])
    cal = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=T, freq="D")})
    cal["month"] = cal["date"].dt.month
    cal["has_event"] = False
    return Panel(name="ramp", freq="D", season=7, support="nonnegative", ids=np.array(["a", "b", "c"]), Y=Y,
                 lengths=np.full(3, T, dtype=np.int32), calendar=cal,
                 prices=np.tile(np.linspace(1, 2, T, dtype=np.float32), (3, 1)),
                 meta=pd.DataFrame({"series_id": ["a", "b", "c"]}))


@pytest.fixture
def m5_like_meta() -> pd.DataFrame:
    """Mini M5-shaped catalogue: 2 states, 3 stores, 2 categories, 3 departments, 4 items."""
    rows = []
    stores = [("CA", "CA_1"), ("CA", "CA_2"), ("TX", "TX_1")]
    items = [("FOODS", "FOODS_1", "FOODS_1_001"), ("FOODS", "FOODS_2", "FOODS_2_001"),
             ("HOBBIES", "HOBBIES_1", "HOBBIES_1_001"), ("HOBBIES", "HOBBIES_1", "HOBBIES_1_002")]
    for st, store in stores:
        for cat, dept, item in items:
            rows.append({"id": f"{item}_{store}", "item_id": item, "dept_id": dept, "cat_id": cat,
                         "store_id": store, "state_id": st})
    return pd.DataFrame(rows)


@pytest.fixture
def intermittent_panel() -> Panel:
    rng = np.random.default_rng(0)
    n, T = 20, 51
    Y = (rng.random((n, T)) < 0.25) * rng.integers(1, 5, (n, T))
    Y = Y.astype(np.float32)
    observed = rng.random((n, T)) > 0.05
    cal = pd.DataFrame({"month_index": np.arange(1, T + 1), "date": pd.date_range("1998-01-01", periods=T, freq="MS")})
    cal["month"] = cal["date"].dt.month
    return Panel(name="car_parts", freq="M", season=12, support="nonnegative", ids=np.array([f"s{i}" for i in range(n)]),
                 Y=Y, lengths=np.full(n, T, dtype=np.int32), observed=observed, calendar=cal,
                 meta=pd.DataFrame({"series_id": [f"s{i}" for i in range(n)]}))
