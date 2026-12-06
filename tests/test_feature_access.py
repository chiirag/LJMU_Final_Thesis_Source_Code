import numpy as np
import pandas as pd

from src.experiments.feature_ablation import ARMS, arm_features, build_rows


def test_arms_are_nested():
    sets = [arm_features(a) for a in ARMS]
    assert sets[0] == {"target"} and sets[1] == {"target", "calendar"}
    assert sets[2] == {"target", "calendar", "price"} and sets[3] == sets[4]


def test_design_rows_and_training_count():
    n, T, H, K, step = 80, 600, 28, 27, 14
    Y = np.ones((n, T))
    P = np.ones((n, T))
    cal = pd.DataFrame({"date": pd.date_range("2015-01-01", periods=T, freq="D"), "has_event": False})
    snap = np.zeros((n, T), bool)
    rows = sum(len(build_rows(Y, P, cal, snap, np.full(n, 560 - H - step * k), H, {"target"})) for k in range(K))
    assert rows == 60_480
    X = build_rows(Y, P, cal, snap, np.full(n, 560), H, arm_features("full_refit"))
    assert {"lead", "lag_1", "lag_7", "lag_14", "lag_28", "mean_7", "mean_28", "mean_56", "zero_share_28",
            "wday_sin", "wday_cos", "price_lag14", "price_change", "event_flag", "snap"} <= set(X.columns)
