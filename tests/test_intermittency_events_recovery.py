import numpy as np

from src.evaluation.events import EventConfig, binseg_mean, detect_shocks, detect_shifts, pelt_mean
from src.evaluation.intermittency import adi_cv2, classify
from src.evaluation.recovery import SpikeConfig, first_spike_episode, km_median


def test_adi_cv2_classes():
    adi, cv2, k = adi_cv2(np.array([0, 0, 3, 0, 3, 0, 3, 0]))
    assert adi == 8 / 3 and cv2 == 0 and classify(adi, cv2, k) == "intermittent"
    assert classify(*adi_cv2(np.array([0, 0, 5, 0]))) == "insufficient"
    assert classify(1.0, 1.0, 10) == "erratic" and classify(2.0, 1.0, 10) == "lumpy" and classify(1.0, 0.1, 10) == "smooth"


def test_changepoint_detectors_find_level_shift():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 100), rng.normal(5, 1, 100)])
    pen = 3 * np.log(len(x))
    assert any(abs(c - 100) <= 3 for c in pelt_mean(x, pen, 10))
    assert any(abs(c - 100) <= 3 for c in binseg_mean(x, pen, 10))
    ev = detect_shifts(x, EventConfig(shock_window=28, min_segment=10))
    assert ev and abs(ev[0]["break_index"] - 100) <= 3


def test_shock_detection_and_scheduled_exclusion():
    x = np.full(60, 5.0)
    x[40] = 50
    flags = detect_shocks(x, EventConfig(shock_window=28))
    assert flags[40] and flags.sum() == 1
    sched = np.zeros(60, bool)
    sched[40] = True
    assert not detect_shocks(x, EventConfig(shock_window=28), sched)[40]


def test_ma_recovery_episode_and_km():
    y = np.full(40, 2.0)
    y[::3] = 3.0
    y[25] = 40.0
    ep = first_spike_episode(y, SpikeConfig())
    assert ep is not None and ep["spike_index"] == 26 and ep["time_to_return"] >= 1
    assert km_median(np.array([1, 2, 3, 8]), np.array([False, False, False, True])) == 2
