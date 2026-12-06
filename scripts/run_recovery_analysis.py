"""RQ2: four-period moving-average first-return recovery control (Table 5.7, Figure 5.5)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, datasets, init  # noqa: E402
from src.experiments import recovery_analysis  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "run_recovery_analysis")
    print(recovery_analysis.run(cfg, datasets(cfg, args))["table_5_7"].to_string(index=False))


if __name__ == "__main__":
    main()
