import numpy as np
import pandas as pd
import pytest

from src.statistics.bootstrap import block_bootstrap, cluster_bootstrap, relative_gain
from src.statistics.pairing import paired_losses
from src.statistics.tests import diebold_mariano, holm, newey_west_variance, overlap_bandwidth


def test_holm_known_example():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_newey_west_lag0_is_variance():
    d = np.array([1.0, -1.0, 2.0, 0.0])
    assert np.isclose(newey_west_variance(d, 0), np.var(d))


def test_bandwidth_in_issue_units():
    assert overlap_bandwidth(28, 28, 12) == 0 and overlap_bandwidth(12, 1, 8) == 2


def test_dm_and_bootstraps_run_on_paired_data():
    rng = np.random.default_rng(0)
    d = rng.normal(0.1, 1, 40)
    res = diebold_mariano(d, 2)
    assert np.isfinite(res["statistic"]) and 0 <= res["p_value"] <= 1
    cases = pd.DataFrame({"series_id": np.repeat(np.arange(10), 4), "loss_a": rng.random(40), "loss_b": rng.random(40) + 0.1})
    ci = cluster_bootstrap(cases, "series_id", relative_gain, n_boot=50, seed=1)
    assert ci["lower"] <= ci["upper"]
    short = block_bootstrap(np.array([0.1, 0.2, 0.3]), 2)
    assert "fewer than two credible blocks" in short["note"]


def test_pairing_requires_unique_rows():
    rec = pd.DataFrame({"model": ["a", "a", "b"], "series_id": "s", "origin_id": 1, "lead": 1, "point_functional": "x",
                        "y_true": 1.0, "point": 1.0, "mase_eligible": True, "scale_mase": 1.0, "origin_time": 10})
    with pytest.raises(ValueError):
        paired_losses(rec, "a", "b")
