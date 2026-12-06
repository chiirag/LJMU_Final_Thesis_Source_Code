"""Regenerate every computational figure (PNG, SVG, PDF) with dissertation numbering."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.visualisation.figures import build_all  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None, help="e.g. figure_5_1 figure_6_3")
    p.add_argument("--formats", nargs="*", default=["png", "svg", "pdf"])
    args = p.parse_args()
    cfg = init(args, "generate_figures")
    paths = build_all(cfg, args.only, tuple(args.formats))
    print(f"{len(paths)} figure files written to {cfg['paths']['figures']}")


if __name__ == "__main__":
    main()
