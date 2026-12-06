"""M5 loader: 30,490 item-store daily unit-sales series, calendar, prices, SNAP and events.

Days are numbered 1..1969 as in the competition (``d_1`` .. ``d_1969``). Training history
used for the archive profile ends at day 1,941; the final holdout covers days 1,942-1,969
and is read from ``sales_test_evaluation.csv`` (Nixtla archive) when present.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.panel import Panel
from src.utilities.logging_utils import get_logger

log = get_logger("data.m5")

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
N_BOTTOM = 30490
LAST_TRAIN_DAY = 1941
LAST_DAY = 1969


def _day_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("d_")]
    return sorted(cols, key=lambda c: int(c[2:]))


def load_raw(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(raw_dir)
    base = d / "m5" if (d / "m5").exists() else d
    hits = sorted(base.rglob("calendar.csv"))
    if not hits:
        raise FileNotFoundError(f"calendar.csv not found under {base}; run scripts/download_datasets.py (see data/README.md)")
    d = hits[0].parent  # archives may extract into a nested folder
    out = {
        "calendar": pd.read_csv(d / "calendar.csv"),
        "prices": pd.read_csv(d / "sell_prices.csv"),
        "train": pd.read_csv(d / "sales_train_evaluation.csv"),
    }
    test_path = d / "sales_test_evaluation.csv"
    if test_path.exists():
        out["test"] = pd.read_csv(test_path)
    else:
        log.warning("sales_test_evaluation.csv not found: final holdout days 1,942-1,969 unavailable.")
    return out


def build_panel(raw_dir: str | Path, dtype=np.float32) -> Panel:
    raw = load_raw(raw_dir)
    train = raw["train"]
    meta = train[ID_COLS].copy().reset_index(drop=True)
    day_cols = _day_columns(train)
    Y = np.full((len(train), LAST_DAY), np.nan, dtype=dtype)
    Y[:, : len(day_cols)] = train[day_cols].to_numpy(dtype=dtype)
    if "test" in raw:
        test = raw["test"]
        test_days = _day_columns(test)
        key = ["item_id", "store_id"]
        aligned = meta[key].merge(test[key + test_days], on=key, how="left", validate="one_to_one")
        if aligned[test_days].isna().any().any():
            raise ValueError("Final-holdout rows could not be joined to every training series by item and store.")
        start = int(test_days[0][2:]) - 1
        Y[:, start: start + len(test_days)] = aligned[test_days].to_numpy(dtype=dtype)
    lengths = np.full(len(train), int((~np.isnan(Y)).sum(axis=1).max()), dtype=np.int32)

    calendar = raw["calendar"].copy()
    calendar["day"] = calendar["d"].str[2:].astype(int)
    calendar = calendar.sort_values("day").reset_index(drop=True)
    calendar = calendar[calendar["day"] <= LAST_DAY].reset_index(drop=True)
    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar["has_event"] = calendar[["event_name_1", "event_name_2"]].notna().any(axis=1)

    prices = build_price_matrix(raw["prices"], meta, calendar, dtype=dtype)
    return Panel(
        name="m5", freq="D", season=7, support="nonnegative", ids=meta["id"].to_numpy().astype(str),
        Y=Y, lengths=lengths, observed=None, meta=meta, calendar=calendar, prices=prices,
        extras={"last_train_day": LAST_TRAIN_DAY, "last_day": LAST_DAY,
                "has_final_holdout": bool("test" in raw)},
    )


def build_price_matrix(prices: pd.DataFrame, meta: pd.DataFrame, calendar: pd.DataFrame, dtype=np.float32) -> np.ndarray:
    """Daily effective-week sell price for every bottom series; NaN where not listed."""
    weeks = np.sort(calendar["wm_yr_wk"].unique())
    week_pos = {w: i for i, w in enumerate(weeks)}
    row_index = pd.MultiIndex.from_frame(meta[["store_id", "item_id"]])
    wide = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price", aggfunc="first")
    wide = wide.reindex(index=row_index, columns=weeks)
    weekly = wide.to_numpy(dtype=dtype)
    day_week = calendar["wm_yr_wk"].map(week_pos).to_numpy()
    return weekly[:, day_week]


def calendar_arrays(calendar: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-day arrays indexed by 0-based column (day d -> index d-1)."""
    return {
        "wday": calendar["wday"].to_numpy(),          # 1 = Saturday ... 7 = Friday (competition convention)
        "weekday_iso": calendar["date"].dt.weekday.to_numpy(),  # 0 = Monday
        "month": calendar["month"].to_numpy(),
        "has_event": calendar["has_event"].to_numpy(dtype=bool),
        "snap_CA": calendar["snap_CA"].to_numpy(dtype=bool),
        "snap_TX": calendar["snap_TX"].to_numpy(dtype=bool),
        "snap_WI": calendar["snap_WI"].to_numpy(dtype=bool),
        "event_type_1": calendar["event_type_1"].fillna("").to_numpy(),
    }


def snap_matrix(panel: Panel) -> np.ndarray:
    """(n_series, T) boolean SNAP indicator for each series' state."""
    cal = panel.calendar
    out = np.zeros((panel.n_series, panel.T), dtype=bool)
    for state in ("CA", "TX", "WI"):
        rows = panel.meta["state_id"].to_numpy() == state
        out[rows] = cal[f"snap_{state}"].to_numpy(dtype=bool)[None, : panel.T]
    return out


def sample_feature_access_series(panel: Panel, per_store: int = 8, seed: int = 20261204) -> np.ndarray:
    """Section 4.3 sample: ``per_store`` series per store without replacement.

    Stores are visited in archive order of first appearance and rows are drawn from the
    archive row ordering with a single NumPy default generator seeded once.
    """
    rng = np.random.default_rng(seed)
    stores = pd.unique(panel.meta["store_id"])
    chosen = []
    for store in stores:
        rows = np.flatnonzero(panel.meta["store_id"].to_numpy() == store)
        chosen.append(rng.choice(rows, size=per_store, replace=False))
    return np.concatenate(chosen)
