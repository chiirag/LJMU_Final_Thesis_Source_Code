"""Section 4.5 boundary checks and future-target mutation invariance."""
import numpy as np
import pandas as pd

from src.features.direct import DesignBuilder, FeatureSpec
from src.features.exogenous import PriceVintage
from src.features.target_features import PrefixSums, target_block
from src.models.base import Forecaster
from src.models.simple import MovingAverageForecaster


def test_trailing_mean_and_prefix_scale(ramp_panel):
    view = ramp_panel.history_view(np.arange(3), np.full(3, 40))
    ps = PrefixSums(view.Y)
    w = ps.window(np.array([0]), np.array([40]), 7)
    assert w["mean"][0] == 37.0
    assert float(np.nanmean(view.Y[0])) == 20.5


def test_future_mutation_invariance(ramp_panel):
    spec = FeatureSpec(lags=[1, 7, 14, 28], windows=[7, 28, 56], calendar=True, prices=True, price_delay=14)
    v1 = ramp_panel.history_view(np.arange(3), np.full(3, 40))
    X1, _, _ = DesignBuilder(v1, spec).rows(np.arange(3), np.full(3, 40), 14, with_label=False)
    mutated = ramp_panel.subset(np.arange(3))
    mutated.Y = mutated.Y.copy()
    mutated.Y[:, 40:] += 10_000
    mutated.prices = mutated.prices.copy()
    mutated.prices[:, 40:] *= 50
    v2 = mutated.history_view(np.arange(3), np.full(3, 40))
    X2, _, _ = DesignBuilder(v2, spec).rows(np.arange(3), np.full(3, 40), 14, with_label=False)
    pd.testing.assert_frame_equal(X1, X2)


def test_history_view_masks_future(ramp_panel):
    v = ramp_panel.history_view(np.arange(3), np.array([10, 20, 30]))
    assert np.isnan(v.Y[0, 10:]).all() and not np.isnan(v.Y[0, :10]).any()
    assert list(v.lengths) == [10, 20, 30]
    assert np.isnan(v.prices[2, 30:]).all()


def test_context_window_32(ramp_panel):
    v = ramp_panel.history_view(np.arange(1), np.array([40]))
    ctx = Forecaster.contexts(v, max_len=32)[0]
    assert ctx[0] == 9 and ctx[-1] == 40 and len(ctx) == 32


def test_recursive_three_point_mean():
    hist = [38.0, 39.0, 40.0]
    out = []
    for _ in range(3):
        f = float(np.mean(hist[-3:]))
        out.append(f)
        hist.append(f)
    assert np.allclose(out, [39.0, 39 + 1 / 3, 39 + 4 / 9])


def test_direct_forecast_uses_same_last_values_for_every_lead(ramp_panel):
    v = ramp_panel.history_view(np.arange(1), np.array([40]))
    out = MovingAverageForecaster(window=7).forecast(v, 14)
    assert np.allclose(out.point, 37.0)


def test_price_release_chronology():
    prices = np.arange(1, 81, dtype=float)[None, :]
    rev = pd.DataFrame({"row": [0, 0], "effective_col": [20, 20], "release_col": [39, 41],
                        "revision": [1, 2], "price": [99.0, 555.0]})
    pv = PriceVintage(prices, delay=14, revisions=rev)
    v = pv.visible(np.array([0]), issue_cols=np.array([39]), effective_cols=np.array([20]))
    assert v[0] == 99.0  # revision released at 41 is not yet visible at issue 39 (0-based)
    unreleased = pv.visible(np.array([0]), issue_cols=np.array([39]), effective_cols=np.array([30]))
    assert np.isnan(unreleased[0])  # 30 + 14 > 39


def test_rolling_feature_indexing():
    Y = np.arange(1, 21, dtype=float)[None, :]
    ps = PrefixSums(Y)
    f = target_block(ps, np.array([0]), np.array([10]), lags=[1, 7], windows=[3])
    assert f["lag_1"][0] == 10 and f["lag_7"][0] == 4 and f["roll_mean_3"][0] == 9
