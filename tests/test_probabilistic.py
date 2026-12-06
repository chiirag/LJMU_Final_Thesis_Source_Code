import numpy as np

from src.evaluation.probabilistic import (crossing_rate, crps_empirical, crps_normal, crps_samples,
                                          empirical_quantiles, mean_pinball_x2, rearrange, wis)
from src.utilities.forecast_store import QUANTILE_LEVELS


def test_wis_equals_twice_mean_pinball():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    Q = np.sort(rng.normal(size=(200, 9)), axis=1)
    assert np.allclose(wis(y, Q), mean_pinball_x2(y, Q))


def test_crps_worked_example_and_point_mass():
    assert np.isclose(crps_samples(np.array([1.0]), np.array([[0.0, 2.0]]))[0], 0.5)
    c = 3.0
    y = np.array([1.0])
    assert np.isclose(crps_samples(y, np.full((1, 5), c))[0], abs(c - 1))
    assert np.isclose(wis(y, np.full((1, 9), c))[0], abs(c - 1))  # no universal WIS/CRPS factor


def test_fair_vs_nrg_estimator_differ():
    s = np.array([[0.0, 1.0, 3.0]])
    assert crps_samples(np.array([1.0]), s, fair=True)[0] < crps_samples(np.array([1.0]), s)[0]


def test_crps_normal_matches_large_sample():
    rng = np.random.default_rng(2)
    y = np.array([0.3])
    draws = rng.normal(0, 1, size=(1, 200_000))
    assert abs(crps_samples(y, draws)[0] - crps_normal(y, np.zeros(1), np.ones(1))[0]) < 5e-3


def test_empirical_distribution_crps_and_quantiles():
    s = np.array([0, 0, 1, 2], dtype=float)
    assert np.isclose(crps_empirical(1.0, s), crps_samples(np.array([1.0]), s[None, :])[0])
    q = empirical_quantiles(s)
    assert q[list(QUANTILE_LEVELS).index(0.5)] == 0 and q[-1] == 2


def test_quantile_crossing_and_rearrangement():
    Q = np.array([[1, 2, 3, 2.5, 5, 6, 7, 8, 9]], dtype=float)
    assert crossing_rate(Q) == 1.0
    assert crossing_rate(rearrange(Q)) == 0.0
