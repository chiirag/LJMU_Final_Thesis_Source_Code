import numpy as np

from src.data.panel import Panel
from src.models.base import apply_support, quantiles_from_samples
from src.models.intermittent import CrostonForecaster, TSBForecaster, croston_rate, tsb_rate
from src.models.simple import NaiveForecaster, SeasonalNaiveForecaster, ZeroForecaster


def test_croston_sba_tsb_values():
    x = np.array([0, 0, 4, 0, 2], dtype=float)
    # Croston: z=4, a=3 at first demand; next demand 2 after q=2: z=3.8, a=2.9
    assert np.isclose(croston_rate(x, 0.1), 3.8 / 2.9)
    # TSB: p0 = 1/3, z0 = 4; period 4: p = 0.3; period 5: p = 0.37, z = 3.8
    assert np.isclose(tsb_rate(x, 0.1, 0.1), 0.37 * 3.8)
    assert croston_rate(np.zeros(5)) == 0.0 and tsb_rate(np.zeros(5)) == 0.0


def test_forecast_shapes_and_sba_factor(intermittent_panel):
    v = intermittent_panel.history_view(np.arange(5), np.full(5, 40))
    c = CrostonForecaster(variant="croston").forecast(v, 12)
    s = CrostonForecaster(variant="sba").forecast(v, 12)
    assert c.point.shape == (5, 12)
    assert np.allclose(s.point, c.point * 0.95)
    assert TSBForecaster().forecast(v, 3).point.shape == (5, 3)
    assert np.all(ZeroForecaster().forecast(v, 3).point == 0)


def test_seasonal_naive_repeats_last_cycle():
    Y = np.arange(1, 22, dtype=np.float32)[None, :]
    p = Panel("x", "D", 7, "nonnegative", np.array(["a"]), Y, np.array([21], dtype=np.int32))
    v = p.history_view(np.array([0]), np.array([21]))
    out = SeasonalNaiveForecaster().forecast(v, 10).point[0]
    assert list(out[:7]) == list(range(15, 22)) and out[7] == 15
    assert NaiveForecaster().forecast(v, 2).point[0, 0] == 21


def test_support_and_sample_quantiles():
    s = np.random.default_rng(0).normal(size=(2, 100, 3))
    assert (apply_support(s, "nonnegative") >= 0).all()
    assert np.array_equal(apply_support(s, "real"), s)
    Q = quantiles_from_samples(s)
    assert Q.shape == (2, 9, 3) and (np.diff(Q, axis=1) >= 0).all()
