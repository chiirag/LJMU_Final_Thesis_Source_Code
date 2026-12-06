"""RQ4: annual cost, crossings, sensitivity, Pareto frontier and inventory decision analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.experiments import cost_analysis, inventory_analysis  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--skip-inventory", action="store_true")
    args = p.parse_args()
    cfg = init(args, "run_cost_analysis")
    out = cost_analysis.run(cfg)
    print(out["crossings"].to_string(index=False))
    if not args.skip_inventory:
        print(inventory_analysis.run(cfg)["table_6_1"].to_string(index=False))


if __name__ == "__main__":
    main()
