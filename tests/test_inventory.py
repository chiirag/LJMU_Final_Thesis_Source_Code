import numpy as np

from src.economics.inventory import (DiscreteDistribution, binomial_mixture, expected_loss, newsvendor, poisson,
                                     order_quantity_from_paths, summed_marginal_quantile)


def test_optimal_is_smallest_quantile_at_critical_fractile():
    d = poisson(40)
    r = newsvendor(d, 9, 1)
    q = r["optimal"]
    assert d.cdf(q) >= 0.9 and d.cdf(q - 1) < 0.9
    # marginal cost changes sign at the optimum
    assert expected_loss(d, q + 1, 9, 1) >= expected_loss(d, q, 9, 1) <= expected_loss(d, q - 1, 9, 1)


def test_spare_part_median_zero():
    d = DiscreteDistribution(np.array([0, 1, 2, 4, 8]), np.array([0.72, 0.15, 0.07, 0.04, 0.02]))
    r = newsvendor(d, 19, 1)
    assert r["median"] == 0 and r["optimal"] == 4 and np.isclose(r["cycle_service_optimal"], 98.0)


def test_mixture_is_proper():
    d = binomial_mixture([(0.7, 60, 0.25), (0.3, 60, 0.6)])
    assert np.isclose(d.pmf.sum(), 1.0)


def test_path_aggregation_preserves_dependence():
    rng = np.random.default_rng(0)
    level = rng.normal(10, 3, size=(1, 2000, 1))
    paths = np.repeat(level, 4, axis=2)            # perfectly dependent leads
    q_path = order_quantity_from_paths(paths, 4, 9, 1)[0]
    q_sum = summed_marginal_quantile(paths, 4, 0.9)[0]
    assert np.isclose(q_path, q_sum, rtol=0.02)     # equal only under perfect dependence
    indep = rng.normal(10, 3, size=(1, 4000, 4))
    assert order_quantity_from_paths(indep, 4, 9, 1)[0] < summed_marginal_quantile(indep, 4, 0.9)[0]
