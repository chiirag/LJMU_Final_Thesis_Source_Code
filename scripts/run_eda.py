"""Chapter 4 archive profiles and exploratory analyses (Tables 4.1-4.3, D.1; Figures 4.1-4.4)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.experiments import eda  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "run_eda")
    res = eda.run(cfg)
    for k in ("table_4_1", "table_4_2", "table_4_3"):
        print(res[k].to_string(index=False))


if __name__ == "__main__":
    main()
