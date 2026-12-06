"""RQ2: controlled 80-series LightGBM feature-access experiment (Section 4.3, Table 5.6)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.experiments import feature_ablation  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "run_feature_ablation")
    print(feature_ablation.run(cfg)["table_5_6"].to_string(index=False))


if __name__ == "__main__":
    main()
