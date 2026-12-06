"""Regenerate every computational table (CSV, Excel, Markdown, LaTeX) with dissertation numbering."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.visualisation.tables import build_all  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None, help="e.g. table_5_1 table_H_1")
    p.add_argument("--formats", nargs="*", default=["csv", "xlsx", "md", "tex"])
    args = p.parse_args()
    cfg = init(args, "generate_tables")
    long = build_all(cfg, args.only, tuple(args.formats))
    print(f"{long['table_id'].nunique() if len(long) else 0} tables written to {cfg['paths']['tables']}")


if __name__ == "__main__":
    main()
