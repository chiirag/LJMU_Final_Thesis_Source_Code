import numpy as np

from src.economics.costs import Rates, SystemProfile, crossing, pareto_frontier
import pandas as pd


def _systems():
    s = SystemProfile("frozen", serve_ms_per_series=4.85, serve_tier="gpu", load_seconds=2.64, load_tier="gpu")
    t = SystemProfile("tree", serve_ms_per_series=0.78, serve_tier="cpu", load_seconds=1.42, load_tier="cpu",
                      refit_seconds=892.0, refit_tier="cpu")
    return s, t, Rates(gpu_per_hour=3.0, cpu_per_hour=1.5)


def test_costs_equal_at_crossing():
    s, t, r = _systems()
    c = crossing(s, t, r, 0, 52)
    n = c["crossing"]
    assert np.isclose(s.annual_cost(n, r, 0), t.annual_cost(n, r, 52))
    assert c["status"].startswith("frozen cheaper below")


def test_break_even_formula_matches_appendix_d3_algebra():
    s, t, r = _systems()
    slope_diff = s.slope(r) - t.slope(r)
    assert np.isclose(slope_diff, (4.85e-3 * 3 - 0.78e-3 * 1.5) / 3600)
    Fs, Ft = s.fixed(r, 0), t.fixed(r, 52)
    assert np.isclose(Ft, (1.42 + 892 * 52) * 1.5 / 3600)
    assert np.isclose(crossing(s, t, r, 0, 52)["crossing"], (Ft - Fs) / slope_diff)


def test_parallel_and_negative_crossings():
    a = SystemProfile("a", 1.0, "cpu")
    b = SystemProfile("b", 1.0, "cpu", fixed_overhead_usd=10)
    r = Rates(1.0, 1.0)
    assert np.isnan(crossing(a, b, r, 0, 0)["crossing"])
    c = SystemProfile("c", 2.0, "cpu", fixed_overhead_usd=10)
    assert "no_positive_crossing" in crossing(c, a, r, 0, 0)["status"]


def test_utilisation_scales_rate():
    assert np.isclose(Rates(3.0, 1.5, gpu_utilisation=0.5).per_second("gpu"), 2 * 3.0 / 3600)


def test_pareto():
    df = pd.DataFrame({"model": ["a", "b", "c"], "annual_cost": [1, 2, 3], "wis": [3, 1, 2]})
    assert pareto_frontier(df).set_index("model")["pareto"].to_dict() == {"a": True, "b": True, "c": False}
