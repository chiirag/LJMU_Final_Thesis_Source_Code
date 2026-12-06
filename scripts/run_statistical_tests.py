"""Optional Appendix F inference (paired bootstraps, Diebold-Mariano with HAC variance, Holm).

Disabled by default; run with --force or set statistics.enabled=true.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.statistics import runner  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    cfg = init(args, "run_statistical_tests")
    df = runner.run(cfg, force=args.force)
    print(df.to_string(index=False) if len(df) else "Statistical tests disabled (descriptive comparisons only).")


if __name__ == "__main__":
    main()
