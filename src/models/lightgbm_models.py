"""Pooled LightGBM: direct multi-horizon point and nine-quantile forecasters.

* one shared direct model learns all leads (``lead`` is a predictor)
* point objectives: ``tweedie`` (non-negative sales/units), ``l1``/``regression``/``huber``
  for the signed Dominick profit target (negative values remain admissible)
* nine separate quantile models (objective ``quantile``, alpha = tau); raw quantiles are kept
  and the deterministic monotone rearrangement (sorting) is applied after prediction
* refit policies: ``every_origin`` (refit at each issue), ``frozen`` (keep the first fit,
  update inputs), ``every_k`` (refit every k-th issue)
* hyperparameters: Appendix E defaults, or the result of ``tune`` (chronological validation
  on origins whose targets precede every test origin)
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from src.data.panel import Panel
from src.features.direct import DesignBuilder, FeatureSpec
from src.models.base import Forecaster, ForecastOutput, Q_LEVELS, Timer, apply_support
from src.utilities.logging_utils import get_logger

log = get_logger("models.lightgbm")

SEARCH_SPACE = {
    "learning_rate": [0.03, 0.05, 0.10],
    "num_leaves": [31, 63, 127],
    "min_child_samples": [20, 50, 100],
    "feature_fraction": [0.70, 0.85, 1.00],
}


def _lgb():
    import lightgbm as lgb

    return lgb


class LightGBMForecaster(Forecaster):
    is_global = True

    def __init__(self, features: dict, lgb_params: dict, num_boost_round: int = 1000, quantiles: bool = False,
                 refit_policy: str = "every_origin", refit_every: int = 1, train_origins: int = 27,
                 train_origin_step: int = 14, min_train_origin: int = 1, train_series_fraction: float = 1.0,
                 name: str | None = None, seed: int = 0, **params: Any):
        super().__init__(features=features, lgb_params=lgb_params, num_boost_round=num_boost_round, quantiles=quantiles,
                         refit_policy=refit_policy, refit_every=refit_every, train_origins=train_origins,
                         train_origin_step=train_origin_step, train_series_fraction=train_series_fraction, **params)
        self.spec = FeatureSpec.from_dict(features)
        self.lgb_params = dict(lgb_params)
        self.num_boost_round = int(num_boost_round)
        self.quantiles = bool(quantiles)
        self.refit_policy = refit_policy
        self.refit_every = int(refit_every)
        self.train_origins = int(train_origins)
        self.train_origin_step = int(train_origin_step)
        self.min_train_origin = int(min_train_origin)
        self.train_series_fraction = float(train_series_fraction)
        self.seed = int(seed)
        self.name = name or ("lgbm_quantile" if quantiles else "lgbm_point")
        self.revision = f"lightgbm-{refit_policy}"
        self.produces_quantiles = self.quantiles
        self.boosters: dict[float | str, Any] = {}
        self.n_calls = 0
        self.fit_log: list[dict] = []

    # ------------------------------------------------------------------ fitting
    def _objective_params(self, tau: float | None) -> dict:
        p = {"verbosity": -1, "seed": self.seed, "deterministic": True, **self.lgb_params}
        if tau is not None:
            p["objective"] = "quantile"
            p["alpha"] = float(tau)
        return p

    def fit(self, view: Panel, horizon: int) -> dict:
        lgb = _lgb()
        builder = DesignBuilder(view, self.spec)
        issue = view.extras["origin_times"]
        with Timer() as tf:
            X, y, _ = builder.training_set(issue, horizon, self.train_origins, self.train_origin_step,
                                           self.min_train_origin, self.train_series_fraction, self.seed)
        cat = [c for c in builder.cat_codes]
        with Timer() as tt:
            boosters = {}
            targets = list(Q_LEVELS) if self.quantiles else [None]
            for tau in targets:
                ds = lgb.Dataset(X, label=y, categorical_feature=cat or "auto", free_raw_data=False)
                boosters[tau if tau is not None else "point"] = lgb.train(
                    self._objective_params(tau), ds, num_boost_round=self.num_boost_round)
        self.boosters = boosters
        info = {"issue_time_max": int(np.max(issue)), "train_rows": int(len(y)), "feature_seconds": tf.elapsed,
                "fit_seconds": tt.elapsed, "n_features": X.shape[1]}
        self.fit_log.append(info)
        log.info("%s fitted on %d rows (%d features) in %.1fs (+%.1fs features)", self.name, len(y), X.shape[1],
                 tt.elapsed, tf.elapsed)
        return info

    def save_boosters(self, directory) -> None:
        from pathlib import Path

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for key, booster in self.boosters.items():
            booster.save_model(str(d / f"booster_{key}.txt"))

    def load_boosters(self, directory) -> bool:
        from pathlib import Path

        lgb = _lgb()
        d = Path(directory)
        keys = list(Q_LEVELS) if self.quantiles else ["point"]
        files = {k: d / f"booster_{k}.txt" for k in keys}
        if not all(f.exists() for f in files.values()):
            return False
        self.boosters = {k: lgb.Booster(model_file=str(f)) for k, f in files.items()}
        return True

    def _needs_refit(self) -> bool:
        if not self.boosters:
            return True
        if self.refit_policy == "frozen":
            return False
        if self.refit_policy == "every_k":
            return self.n_calls % max(1, self.refit_every) == 0
        return True

    # ------------------------------------------------------------------ forecasting
    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        fit_info = None
        refit = self._needs_refit()
        with Timer() as t_total:
            if refit:
                fit_info = self.fit(view, horizon)
            builder = DesignBuilder(view, self.spec)
            rows = np.arange(view.n_series)
            s = view.extras["origin_times"].astype(int)
            with Timer() as t_feat:
                X, _, scale = builder.rows(rows, s, horizon, with_label=False)
            with Timer() as t_pred:
                if self.quantiles:
                    raw = np.stack([self.boosters[tau].predict(X) for tau in Q_LEVELS], axis=1) * scale[:, None]
                    raw = raw.reshape(len(rows), horizon, len(Q_LEVELS)).transpose(0, 2, 1)
                    Q = np.sort(raw, axis=1)
                    point = Q[:, list(Q_LEVELS).index(0.5), :]
                else:
                    point = (self.boosters["point"].predict(X) * scale).reshape(len(rows), horizon)
                    raw = Q = None
        self.n_calls += 1
        out = ForecastOutput(
            point=apply_support(point, view.support),
            point_functional="quantile_0.5" if self.quantiles else f"objective:{self.lgb_params.get('objective', 'l2')}",
            quantiles=apply_support(Q, view.support), quantiles_raw=raw, runtime_s=t_total.elapsed,
            crps_method=None, fallback=["none"] * len(rows),
        )
        out.meta.update({"refit": refit, "fit_info": fit_info, "predict_feature_seconds": t_feat.elapsed,
                         "predict_seconds": t_pred.elapsed,
                         "quantile_crossing_rate": float(np.mean(np.any(np.diff(raw, axis=1) < 0, axis=1))) if raw is not None else None})
        return out


# ====================================================================== tuning
def candidate_grid(space: dict | None = None, search: str = "grid", n_candidates: int | None = None, seed: int = 0) -> list[dict]:
    space = space or SEARCH_SPACE
    keys = list(space)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[space[k] for k in keys])]
    if search == "random" and n_candidates and n_candidates < len(combos):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(combos), size=n_candidates, replace=False)
        combos = [combos[i] for i in sorted(idx)]
    return combos


def tune(panel: Panel, validation_issue_times: list[np.ndarray], horizon: int, features: dict, base_params: dict,
         search: str = "grid", n_candidates: int | None = None, max_rounds: int = 2000, early_stopping: int = 100,
         train_origins: int = 27, train_origin_step: int = 14, series_fraction: float = 1.0, seed: int = 0,
         ) -> tuple[dict, pd.DataFrame]:
    """Chronological validation over the Section 3.3 search space.

    ``validation_issue_times`` holds one array per validation slot with each series' issue time
    (-1 = series not eligible at that slot); for common-calendar panels every entry is equal.
    For each candidate and slot the model is trained on origins before the issue time, early
    stopped on the slot's targets and scored by pooled scaled MAE (MAE / mean |y|). The
    candidate with the lowest mean score is selected and its median best iteration becomes
    ``num_boost_round``. Validation targets precede every test origin (origin design).
    """
    lgb = _lgb()
    spec = FeatureSpec.from_dict(features)
    results = []
    for cand in candidate_grid(search=search, n_candidates=n_candidates, seed=seed):
        params = {"verbosity": -1, "seed": seed, "deterministic": True, **base_params, **cand}
        scores, rounds = [], []
        for v_all in validation_issue_times:
            v_all = np.asarray(v_all, dtype=int)
            rows = np.flatnonzero(v_all > 0)
            if len(rows) == 0:
                continue
            v = v_all[rows]
            view = panel.history_view(rows, v + horizon)
            view.extras["origin_times"] = v
            builder = DesignBuilder(view, spec)
            Xtr, ytr, _ = builder.training_set(v, horizon, train_origins, train_origin_step, 1, series_fraction, seed)
            Xva, yva, scale = builder.rows(np.arange(len(rows)), v, horizon, with_label=True)
            ok = np.isfinite(yva)
            cat = list(builder.cat_codes)
            dtr = lgb.Dataset(Xtr, label=ytr, categorical_feature=cat or "auto")
            dva = lgb.Dataset(Xva[ok], label=yva[ok], categorical_feature=cat or "auto", reference=dtr)
            booster = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                                callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
            pred = booster.predict(Xva[ok], num_iteration=booster.best_iteration) * scale[ok]
            truth = yva[ok] * scale[ok]
            denom = float(np.nanmean(np.abs(truth))) or 1.0
            scores.append(float(np.mean(np.abs(truth - pred)) / denom))
            rounds.append(int(booster.best_iteration or max_rounds))
        if scores:
            results.append({**cand, "score": float(np.mean(scores)), "rounds": int(np.median(rounds)),
                            "per_slot_scores": scores})
    if not results:
        raise ValueError("No validation slot had eligible series; check evaluation.origins validation settings")
    table = pd.DataFrame(results).sort_values("score").reset_index(drop=True)
    best = table.iloc[0].to_dict()
    chosen = {k: best[k] for k in SEARCH_SPACE}
    chosen["num_boost_round"] = int(best["rounds"])
    return chosen, table
