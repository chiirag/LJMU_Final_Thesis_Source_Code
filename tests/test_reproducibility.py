import numpy as np
import pandas as pd

from src.data.m5 import sample_feature_access_series
from src.data.monash import stratified_sample
from src.data.panel import Panel
from src.utilities.seeds import derive_seed


def test_derive_seed_stable():
    assert derive_seed(20261204, "chronos_large", 1913) == derive_seed(20261204, "chronos_large", 1913)
    assert derive_seed(1, "a") != derive_seed(1, "b")


def test_feature_access_sampler_per_store():
    stores = np.repeat([f"S{i}" for i in range(10)], 30)
    meta = pd.DataFrame({"store_id": stores})
    p = Panel("m5", "D", 7, "nonnegative", np.arange(300).astype(str), np.zeros((300, 5), np.float32),
              np.full(300, 5, np.int32), meta=meta)
    a = sample_feature_access_series(p, 8, 20261204)
    b = sample_feature_access_series(p, 8, 20261204)
    assert np.array_equal(a, b) and len(a) == 80 and len(set(a)) == 80
    assert (pd.Series(stores[a]).value_counts() == 8).all()


def test_stratified_sample_deterministic():
    rng = np.random.default_rng(0)
    L = rng.integers(28, 393, 500)
    Y = np.full((500, 393), np.nan, np.float32)
    for i, l in enumerate(L):
        Y[i, :l] = rng.normal(size=l)
    p = Panel("dominick", "W", 52, "real", np.arange(500).astype(str), Y, L.astype(np.int32))
    s1, s2 = stratified_sample(p, 100, 7), stratified_sample(p, 100, 7)
    assert np.array_equal(s1, s2) and len(s1) == 100 and len(set(s1)) == 100
