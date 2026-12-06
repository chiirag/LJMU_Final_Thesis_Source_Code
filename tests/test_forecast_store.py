import numpy as np
import pandas as pd

from src.utilities.forecast_store import ForecastStore, PartitionKey


def test_write_resume_and_samples(tmp_path):
    st = ForecastStore(tmp_path, "benchmark")
    key = PartitionKey("car_parts", "m", 32)
    rec = pd.DataFrame({"dataset": "car_parts", "series_id": ["a", "a"], "model": "m", "origin_id": 32, "lead": [1, 2],
                        "y_true": [1.0, 2.0], "point": [1.5, 1.5]})
    samples = np.random.default_rng(0).normal(size=(1, 10, 2))
    st.write_partition(key, rec, "k1", samples=samples, sample_series_ids=["a"])
    assert st.is_complete(key, "k1") and not st.is_complete(key, "k2")
    back = st.load("car_parts")
    assert len(back) == 2 and set(back["model"]) == {"m"}
    z = st.load_samples("car_parts", "m", 32)
    assert np.allclose(z["samples"], samples.astype(np.float32))
