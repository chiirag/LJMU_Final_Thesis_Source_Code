"""Calendar, price, event and SNAP features under explicit issue-time availability rules.

Availability assumptions (Section 3.2, Table 3.2, Appendix E.2) - all configurable:

* weekday / month of the target date are deterministic and always known
* calendar events and SNAP benefit days are usable for a target date only if they were
  published at issue: ``event_publication_lead`` periods (``None`` = published in advance)
* prices: the M5 price file holds effective-week prices without release timestamps. The
  archival assumption is a publication delay of ``price_delay`` days (14): at issue day ``s``
  only prices effective on or before ``s - price_delay`` are visible. Prices on target dates
  are never used.

``PriceVintage`` additionally supports a revision log (effective time, release time, revision
identifier): for an effective date ``v`` the snapshot selects the latest revision with release
time ``<= s`` (eq. 3.1). With the archival M5 file every revision has release time
``v + price_delay``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def cyclic(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    ang = 2 * np.pi * (values % period) / period
    return np.sin(ang), np.cos(ang)


def calendar_block(calendar: pd.DataFrame | None, target_cols: np.ndarray, freq: str,
                   include_events: bool = False, snap_rows: np.ndarray | None = None,
                   issue_cols: np.ndarray | None = None, event_publication_lead: int | None = None) -> dict[str, np.ndarray]:
    """Features of the target date (0-based column ``target_cols``)."""
    feats: dict[str, np.ndarray] = {}
    if calendar is None:
        return feats
    tc = np.clip(target_cols, 0, len(calendar) - 1)
    if freq == "D":
        wd = calendar["date"].dt.weekday.to_numpy()[tc]
        feats["wday_sin"], feats["wday_cos"] = cyclic(wd, 7)
        feats["month"] = calendar["month"].to_numpy()[tc].astype(float)
        feats["day_of_month"] = calendar["date"].dt.day.to_numpy()[tc].astype(float)
    elif freq == "M":
        feats["month"] = calendar["month"].to_numpy()[tc].astype(float)
        feats["month_sin"], feats["month_cos"] = cyclic(feats["month"] - 1, 12)
    if include_events:
        published = np.ones(len(tc), dtype=bool)
        if event_publication_lead is not None and issue_cols is not None:
            published = (target_cols - issue_cols) <= event_publication_lead
        ev = calendar["has_event"].to_numpy(dtype=bool)[tc] if "has_event" in calendar else np.zeros(len(tc), bool)
        feats["event_flag"] = np.where(published, ev.astype(float), np.nan)
        if "event_type_1" in calendar:
            codes = pd.Categorical(calendar["event_type_1"].fillna("none")).codes
            feats["event_type"] = np.where(published, codes[tc].astype(float), np.nan)
        if snap_rows is not None:
            feats["snap"] = np.where(published, snap_rows.astype(float), np.nan)
    return feats


@dataclass
class PriceVintage:
    """Release-aware price lookup. ``prices`` is (n_series, T) by effective day."""

    prices: np.ndarray
    delay: int = 14
    revisions: pd.DataFrame | None = None  # optional: row, effective_col, release_col, revision, price

    def visible(self, rows: np.ndarray, issue_cols: np.ndarray, effective_cols: np.ndarray) -> np.ndarray:
        """Price for ``effective_cols`` as known at ``issue_cols`` (0-based), NaN if unreleased."""
        out = np.full(len(rows), np.nan)
        released = effective_cols + self.delay <= issue_cols
        ok = released & (effective_cols >= 0)
        out[ok] = self.prices[rows[ok], effective_cols[ok]]
        if self.revisions is not None and len(self.revisions):
            rev = self.revisions
            key = pd.DataFrame({"row": rows, "effective_col": effective_cols, "issue": issue_cols, "pos": np.arange(len(rows))})
            m = key.merge(rev, on=["row", "effective_col"], how="inner")
            m = m[m["release_col"] <= m["issue"]].sort_values(["pos", "release_col", "revision"])
            latest = m.groupby("pos").tail(1)
            out[latest["pos"].to_numpy()] = latest["price"].to_numpy()
        return out


def price_block(pv: PriceVintage, rows: np.ndarray, s: np.ndarray, change_gap: int = 28,
                relative_window: int = 364) -> dict[str, np.ndarray]:
    """Issue-time price features: last visible price, its change and its relative level.

    With issue at final observed day ``s`` (1-based) the visible price is the one effective on
    day ``s - delay`` (0-based column ``s - delay - 1``); the change compares it with the price
    ``change_gap`` days earlier (day ``s - delay - change_gap``).
    """
    last_col = s - pv.delay - 1
    issue_col = s - 1
    p_now = pv.visible(rows, issue_col, last_col)
    p_then = pv.visible(rows, issue_col, last_col - change_gap)
    feats = {"price_lag": p_now, "price_change": p_now - p_then}
    lo = np.clip(last_col - relative_window + 1, 0, None)
    rel = np.full(len(rows), np.nan)
    P = pv.prices
    for k in np.unique(np.stack([lo, last_col], axis=1), axis=0):
        a, b = int(k[0]), int(k[1])
        if b < 0:
            continue
        sel = (lo == a) & (last_col == b)
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmean(P[rows[sel], a: b + 1], axis=1)
        rel[sel] = p_now[sel] / m
    feats["price_relative"] = rel
    return feats
