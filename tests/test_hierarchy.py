import numpy as np

from src.data.hierarchy import M5_LEVELS, build_m5_hierarchy
from src.evaluation.m5_wrmsse import cutoff_weights, wrmsse_at_cutoff


def test_hierarchy_levels_and_aggregation(m5_like_meta):
    h = build_m5_hierarchy(m5_like_meta, validate=False)
    counts = h.node_counts().set_index("level")["nodes"].to_dict()
    assert counts[1] == 1 and counts[2] == 2 and counts[3] == 3 and counts[10] == 4 and counts[12] == 12
    assert len(counts) == len(M5_LEVELS)
    bottom = np.arange(12, dtype=float)
    agg = h.aggregate(bottom)
    assert agg[0] == bottom.sum()
    # every bottom series appears exactly once per level
    assert np.allclose(np.asarray(h.S.sum(axis=0)).ravel(), 12)


def test_revenue_weights_sum_to_one_and_perfect_forecast(m5_like_meta):
    h = build_m5_hierarchy(m5_like_meta, validate=False)
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 5, size=(12, 100)).astype(float)
    P = np.full((12, 100), 2.0)
    cw = cutoff_weights(h, Y, P, 72)
    assert np.isclose(cw.weights.sum(), 1.0)
    res = wrmsse_at_cutoff(h, cw, Y[:, 72:100], Y[:, 72:100])
    assert np.isclose(res["wrmsse"], 0.0)
