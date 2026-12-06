"""ADI-CV^2 demand classification (Syntetos et al., 2005; Section 2.2, Figure 4.3).

ADI  = exposure periods / number of positive observations
CV^2 = (sample SD / mean)^2 of the positive demand sizes (ddof = 1)

Classes at the conventional thresholds ADI = 1.32 and CV^2 = 0.49:
smooth (ADI < 1.32, CV^2 < 0.49), intermittent (ADI >= 1.32, CV^2 < 0.49),
erratic (ADI < 1.32, CV^2 >= 0.49), lumpy (both >= thresholds).
Fewer than two positive observations makes CV^2 undefined -> ``insufficient``.

``exposure='full_grid'`` uses the whole supplied history (the Chapter 4 description).
``exposure='from_first_positive'`` trims leading zeros. A class used to *select* a forecast
must be recomputed on the training prefix at each origin (``classify_prefix``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49


def adi_cv2(x: np.ndarray, exposure: str = "full_grid") -> tuple[float, float, int]:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if exposure == "from_first_positive":
        pos = np.flatnonzero(x > 0)
        x = x[pos[0]:] if len(pos) else x[:0]
    positives = x[x > 0]
    k = len(positives)
    adi = len(x) / k if k > 0 else np.inf
    if k < 2:
        return adi, np.nan, k
    m = positives.mean()
    cv2 = (positives.std(ddof=1) / m) ** 2 if m > 0 else np.nan
    return adi, cv2, k


def classify(adi: float, cv2: float, n_positive: int, adi_t: float = ADI_THRESHOLD, cv2_t: float = CV2_THRESHOLD) -> str:
    if n_positive < 2 or not np.isfinite(cv2):
        return "insufficient"
    if adi < adi_t:
        return "smooth" if cv2 < cv2_t else "erratic"
    return "intermittent" if cv2 < cv2_t else "lumpy"


def classify_panel(Y: np.ndarray, ids: np.ndarray, lengths: np.ndarray | None = None, exposure: str = "full_grid",
                   adi_t: float = ADI_THRESHOLD, cv2_t: float = CV2_THRESHOLD) -> pd.DataFrame:
    rows = []
    for i in range(Y.shape[0]):
        L = int(lengths[i]) if lengths is not None else Y.shape[1]
        adi, cv2, k = adi_cv2(Y[i, :L], exposure)
        rows.append((ids[i], adi, cv2, k, classify(adi, cv2, k, adi_t, cv2_t)))
    return pd.DataFrame(rows, columns=["series_id", "adi", "cv2", "n_positive", "demand_class"])


def classify_prefix(prefix: np.ndarray, exposure: str = "full_grid") -> str:
    adi, cv2, k = adi_cv2(prefix, exposure)
    return classify(adi, cv2, k)
