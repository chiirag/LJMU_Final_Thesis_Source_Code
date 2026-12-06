"""Consistent academic styling and multi-format export."""
from __future__ import annotations

from pathlib import Path

MODEL_LABELS = {
    "arima": "ARIMA", "ets": "ETS", "lgbm_point": "Tree point", "lgbm_quantile": "Tree quantiles",
    "lgbm_point_frozen": "Frozen tree", "chronos_mini": "Chronos mini", "chronos_small": "Chronos small",
    "chronos_base": "Chronos base", "chronos_large": "Chronos large", "lag_llama": "Lag-Llama",
    "zero": "Zero", "naive": "Naive", "seasonal_naive": "Seasonal naive", "moving_average_28": "Trailing mean 28",
    "moving_average_4": "Moving average 4", "croston": "Croston", "sba": "SBA", "tsb": "TSB",
    "empirical_prefix": "Empirical prefix",
}
MODEL_ORDER = ["arima", "ets", "lgbm_point", "lgbm_quantile", "lgbm_point_frozen", "chronos_mini", "chronos_small",
               "chronos_base", "chronos_large", "lag_llama"]
DATASET_LABELS = {"m5": "M5", "dominick": "Dominick", "car_parts": "Car Parts"}
# Okabe-Ito colour-blind-safe palette
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000", "#999999"]
MODEL_COLOURS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(MODEL_ORDER)}


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "figure.dpi": 110,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_figure(fig, out_dir: str | Path, stem: str, formats=("png", "svg", "pdf")) -> list[Path]:
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, format=fmt)
        paths.append(p)
    plt.close(fig)
    return paths
