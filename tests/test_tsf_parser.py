import numpy as np

from src.data.panel import from_ragged
from src.data.tsf import read_tsf

TSF = """# comment
@relation demo
@attribute series_name string
@attribute start_timestamp date
@frequency monthly
@horizon 12
@missing true
@equallength false
@data
T1:1998-01-01 00-00-00:1,2,?,4
T2:1998-01-01 00-00-00:0,0,5
"""


def test_parse_values_missing_and_ids(tmp_path):
    p = tmp_path / "demo.tsf"
    p.write_text(TSF, encoding="cp1252")
    d = read_tsf(p)
    assert d.n_series == 2
    assert d.ids() == ["T1", "T2"]
    assert d.frequency == "monthly" and d.horizon == 12 and d.contains_missing is True
    assert np.isnan(d.values[0][2]) and d.values[0][3] == 4
    Y, L = from_ragged(d.values)
    assert Y.shape == (2, 4) and list(L) == [4, 3] and np.isnan(Y[1, 3])
