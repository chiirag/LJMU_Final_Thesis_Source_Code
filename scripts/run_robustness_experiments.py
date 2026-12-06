"""RQ2: regime labelling, event-to-normal degradation, bias, event counts and model recovery."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, datasets, init  # noqa: E402
from src.experiments import robustness  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--skip-frozen", action="store_true", help="do not generate the frozen LightGBM arm")
    args = p.parse_args()
    cfg = init(args, "run_robustness")
    ds = datasets(cfg, args)
    if not args.skip_frozen:
        robustness.generate_frozen_tree(cfg, ds, resume=not args.no_resume)
    out = robustness.run(cfg, ds)
    if "table_5_5" in out:
        print(out["table_5_5"].to_string(index=False))


if __name__ == "__main__":
    main()
