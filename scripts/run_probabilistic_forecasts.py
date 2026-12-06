"""RQ3: empirical-distribution control and probabilistic evaluation from stored forecasts.

Quantile LightGBM, Chronos, Lag-Llama, ARIMA and ETS distributions are produced by
run_point_forecasts.py (one pass stores points, quantiles and sample paths).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, datasets, init  # noqa: E402
from src.experiments import probabilistic  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--evaluate-only", action="store_true")
    args = p.parse_args()
    cfg = init(args, "run_probabilistic_forecasts")
    if not args.evaluate_only:
        probabilistic.generate_controls(cfg, resume=not args.no_resume)
    probabilistic.evaluate(cfg, datasets(cfg, args), "benchmark")
    probabilistic.evaluate(cfg, datasets(cfg, args), "final_holdout")


if __name__ == "__main__":
    main()
