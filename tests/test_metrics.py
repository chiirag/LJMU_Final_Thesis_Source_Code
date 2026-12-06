import numpy as np
import pandas as pd

from src.evaluation.metrics import case_metrics, materiality, relative_improvement, rounding_bounds, smape_terms
from src.evaluation.scaling import seasonal_abs_scale, squared_step_scale


def test_seasonal_scale_lags():
    x = np.tile(np.arange(7, dtype=float), 4)
    assert seasonal_abs_scale(x, 7) == 0.0              # perfectly periodic -> zero denominator
    assert seasonal_abs_scale(np.arange(10.0), 1) == 1.0
    assert np.isnan(seasonal_abs_scale(np.arange(12.0), 12))  # too short for an annual lag
    assert seasonal_abs_scale(np.arange(30.0), 12) == 12.0


def test_rmsse_scale_starts_after_first_sale():
    x = np.array([0, 0, 0, 2, 4, 6], dtype=float)
    assert squared_step_scale(x, "first_nonzero") == 4.0


def test_smape_joint_zero_and_bounds():
    t = smape_terms(np.array([0.0, 0.0, 1.0]), np.array([0.0, 5.0, 1.0]))
    assert t[0] == 0 and t[1] == 200 and t[2] == 0


def test_rounding_and_materiality():
    lo, hi = rounding_bounds(0.845, 0.889)
    assert round(lo, 2) == 4.84 and round(hi, 2) == 5.06
    g = relative_improvement(0.845, 0.889)
    assert materiality(g, 5.0, (lo, hi)) == "Borderline"
    assert materiality(7.11) == "Yes" and materiality(3.71) == "No"


def test_case_metrics_with_mask():
    rec = pd.DataFrame({"model": "m", "series_id": "s", "origin_id": 1, "lead": [1, 2, 3],
                        "y_true": [1.0, 0.0, 3.0], "point": [2.0, 2.0, 2.0], "y_observed": [True, False, True],
                        "scale_mase": 1.0, "scale_rmsse": 1.0, "mase_eligible": True, "rmsse_eligible": True})
    allc = case_metrics(rec, 3)
    masked = case_metrics(rec, 3, "y_observed")
    assert np.isclose(allc["mae"].iloc[0], (1 + 2 + 1) / 3)
    assert np.isclose(masked["mae"].iloc[0], 1.0) and masked["n_cells"].iloc[0] == 2
    assert np.isclose(allc["bias"].iloc[0], (1 + 2 - 1) / 3)  # forecast minus actual
