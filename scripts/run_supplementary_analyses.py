"""Appendix C analytical and simulated scenarios (kept separate from empirical benchmarks)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.experiments import supplementary  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "run_supplementary")
    for k, df in supplementary.run(cfg).items():
        print(f"--- {k}\n{df.head(12).to_string(index=False)}")


if __name__ == "__main__":
    main()
