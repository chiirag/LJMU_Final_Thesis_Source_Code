"""Produce the results report (Markdown) and dissertation_results_comparison.xlsx.

Run after generate_tables.py. Original dissertation values (docs/dissertation_reported_values.csv)
are used only for the manuscript comparison workbook - never for training, selection or evaluation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.visualisation.report import write_report  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "generate_dissertation_report")
    report, xlsx = write_report(cfg)
    print(f"Report: {report}\nComparison workbook: {xlsx}")


if __name__ == "__main__":
    main()
