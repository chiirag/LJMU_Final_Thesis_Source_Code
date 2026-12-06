"""Controlled LightGBM feature-access experiment (Sections 4.3, 5.3; Appendix E.2; Table 5.6, Fig 5.4).

Design (fixed before scoring)
* 8 item-store series per store (80 in total), archive row order, seed 20261204
* issue cutoffs 1,857, 1,885, 1,913 and 1,941; 28 consecutive target days each
* one shared direct tree for leads 1..28 with ``lead`` as a predictor
* 27 training origins per refit, 14 days apart, from 28 to 392 days before issue
  (27 x 28 x 80 = 60,480 training rows)
* L1 objective, 90 rounds, learning rate 0.05, 31 leaves, min child 50, 2 threads,
  deterministic, column-wise histograms - identical for every arm

Arms
1 target-only:  lead; lags 1, 7, 14, 28 (relative to the first future day); trailing means
                over 7, 28, 56 days; trailing 28-day zero share
2 calendar:     + sine/cosine of the target weekday
3 price:        + price effective 14 days before the final observed day and its change from
                the price 28 days earlier (14-day publication-delay assumption)
4 full refit:   + target-date event flag and the state's SNAP indicator (published calendars)
5 full frozen:  arm 4 inputs, parameters from the first issue (1,857) retained

No future target, target-date price or retrospective shock indicator enters any arm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.m5 import sample_feature_access_series, snap_matrix
from src.evaluation.scaling import seasonal_abs_scale
from src.experiments import common
from src.features.exogenous import PriceVintage, cyclic, price_block
from src.features.target_features import PrefixSums
from src.utilities.config import get_dotted
from src.utilities.io import write_json, write_parquet
from src.utilities.logging_utils import get_logger

log = get_logger("experiments.feature_access")

ARMS = ("target_only", "calendar", "price", "full_refit", "full_frozen")


def arm_features(arm: str) -> set[str]:
    base = {"target"}
    if arm in ("calendar", "price", "full_refit", "full_frozen"):
        base.add("calendar")
    if arm in ("price", "full_refit", "full_frozen"):
        base.add("price")
    if arm in ("full_refit", "full_frozen"):
        base.add("events")
    return base


def build_rows(Yv: np.ndarray, prices: np.ndarray, calendar: pd.DataFrame, snap: np.ndarray, s: np.ndarray,
               horizon: int, blocks: set[str], lags=(1, 7, 14, 28), windows=(7, 28, 56), zero_window: int = 28,
               price_delay: int = 14, price_gap: int = 28) -> pd.DataFrame:
    """Design rows for every series at per-row origins ``s`` (only columns < s are read)."""
    n = Yv.shape[0]
    ps = PrefixSums(Yv)
    R = np.repeat(np.arange(n), horizon)
    S = np.repeat(s, horizon)
    lead = np.tile(np.arange(1, horizon + 1), n)
    f = {"lead": lead.astype(float)}
    for l in lags:
        f[f"lag_{l}"] = ps.lag(R, S, l)
    for w in windows:
        f[f"mean_{w}"] = ps.window(R, S, w)["mean"]
    f[f"zero_share_{zero_window}"] = ps.window(R, S, zero_window)["zero_share"]
    tcol = S + lead - 1
    if "calendar" in blocks:
        wd = calendar["date"].dt.weekday.to_numpy()[np.clip(tcol, 0, len(calendar) - 1)]
        f["wday_sin"], f["wday_cos"] = cyclic(wd, 7)
    if "price" in blocks:
        pb = price_block(PriceVintage(prices, delay=price_delay), R, S, change_gap=price_gap)
        f["price_lag14"], f["price_change"] = pb["price_lag"], pb["price_change"]
    if "events" in blocks:
        tc = np.clip(tcol, 0, len(calendar) - 1)
        f["event_flag"] = calendar["has_event"].to_numpy(dtype=float)[tc]
        f["snap"] = snap[R, tc].astype(float)
    return pd.DataFrame(f)


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    import lightgbm as lgb

    fa = get_dotted(cfg, "feature_access")
    panel = common.panel(cfg, "m5", purpose="profile")
    idx = sample_feature_access_series(panel, int(fa["per_store"]), int(fa["seed"]))
    sub = panel.subset(idx)
    snap = snap_matrix(sub)
    cutoffs = [int(c) for c in fa["cutoffs"]]
    H, K, step = int(fa["horizon"]), int(fa["train_origins"]), int(fa["train_origin_step"])
    params = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
              "num_threads": 2, "deterministic": True, "force_col_wise": True, "verbosity": -1,
              "seed": int(fa["seed"]), **(fa.get("lgb_params") or {})}
    rounds = int(fa.get("num_boost_round", 90))
    mdir = common.metrics_dir(cfg)
    write_parquet(pd.DataFrame({"series_id": sub.ids, "archive_row": idx, "store_id": sub.meta["store_id"]}),
                  mdir / "feature_access" / "selected_series.parquet")
    frozen_booster = None
    rows = []
    for c in cutoffs:
        view = sub.history_view(np.arange(sub.n_series), np.full(sub.n_series, c))
        Yv, Pv = view.Y, view.prices
        Ytrue = sub.Y[:, c: c + H].astype(float)
        scales = np.array([seasonal_abs_scale(sub.Y[i, :c], 7) for i in range(sub.n_series)])
        for arm in ARMS:
            blocks = arm_features(arm)
            refit = not (arm == "full_frozen" and frozen_booster is not None)
            train_rows = 0
            if refit:
                Xs, ys = [], []
                for k in range(K):
                    s = c - H - step * k  # 28 ... 392 days before issue
                    X = build_rows(Yv, Pv, sub.calendar, snap, np.full(sub.n_series, s), H, blocks,
                                   price_delay=int(fa["price_delay"]))
                    cols = s + X["lead"].to_numpy(int) - 1
                    y = Yv[np.repeat(np.arange(sub.n_series), H), cols]
                    Xs.append(X)
                    ys.append(y)
                Xtr, ytr = pd.concat(Xs, ignore_index=True), np.concatenate(ys)
                ok = np.isfinite(ytr)
                booster = lgb.train(params, lgb.Dataset(Xtr[ok], label=ytr[ok]), num_boost_round=rounds)
                train_rows = int(ok.sum())
                if arm == "full_refit" and c == cutoffs[0]:
                    frozen_booster = booster  # frozen and refitted full trees share their first fit
            else:
                booster = frozen_booster
            Xte = build_rows(Yv, Pv, sub.calendar, snap, np.full(sub.n_series, c), H, blocks,
                             price_delay=int(fa["price_delay"]))
            pred = np.maximum(booster.predict(Xte), 0.0).reshape(sub.n_series, H)
            err = Ytrue - pred
            for i in range(sub.n_series):
                mae = float(np.mean(np.abs(err[i])))
                rows.append({"cutoff": c, "arm": arm, "refresh": "frozen" if arm == "full_frozen" else "refit",
                             "series_id": sub.ids[i], "mae": mae,
                             "mase": mae / scales[i] if scales[i] > 0 else np.nan,
                             "bias": float(np.mean(pred[i] - Ytrue[i])), "train_rows": train_rows,
                             "refitted": bool(refit)})
    cases = pd.DataFrame(rows)
    write_parquet(cases, mdir / "feature_access" / "cases.parquet")
    labels = {"target_only": "Target only", "calendar": "Calendar", "price": "Admissible price",
              "full_refit": "Full covariates", "full_frozen": "Full covariates"}
    t56 = cases.groupby(["arm", "refresh"], sort=False).agg(
        cases=("mae", "size"), mae=("mae", "mean"), mase=("mase", "mean"), bias=("bias", "mean")).reset_index()
    t56["information"] = t56["arm"].map(labels)
    base = t56.loc[t56["arm"] == "target_only", "mase"].iloc[0]
    t56["gain_vs_target_only_pct"] = 100 * (base - t56["mase"]) / base
    by_cut = cases.groupby(["cutoff", "arm"]).agg(mase=("mase", "mean"), mae=("mae", "mean")).reset_index()
    write_parquet(t56, mdir / "feature_access" / "table_5_6.parquet")
    write_parquet(by_cut, mdir / "feature_access" / "by_cutoff.parquet")
    write_json({"expected_training_rows_per_refit": K * H * sub.n_series, "params": params, "rounds": rounds,
                "cutoffs": cutoffs}, mdir / "feature_access" / "design.json")
    return {"table_5_6": t56, "by_cutoff": by_cut, "cases": cases}
