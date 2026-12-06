"""RQ1: generate rolling-origin forecasts (all representations) and evaluate point accuracy.

Examples
  python scripts/run_point_forecasts.py --config configs/gpu.yaml
  python scripts/run_point_forecasts.py --config configs/full.yaml --models lag_llama   # in the Lag-Llama env
  python scripts/run_point_forecasts.py --evaluate-only
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, datasets, init  # noqa: E402
from src.experiments import point_forecasts  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--no-final-holdout", action="store_true")
    args = p.parse_args()
    cfg = init(args, "run_point_forecasts")
    ds = datasets(cfg, args)
    if not args.evaluate_only:
        point_forecasts.generate(cfg, ds, args.models, resume=not args.no_resume, controls=not args.no_controls,
                                 final_holdout=not args.no_final_holdout)
    if not args.generate_only:
        point_forecasts.evaluate(cfg, ds, "benchmark")
        point_forecasts.evaluate(cfg, ds, "final_holdout")


if __name__ == "__main__":
    main()
