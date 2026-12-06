"""Retrospective regime labels and the dissertation's printed values must never reach forecasting."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FORECAST_SIDE = [SRC / "models", SRC / "features", SRC / "evaluation" / "backtest.py",
                 SRC / "experiments" / "point_forecasts.py", SRC / "experiments" / "feature_ablation.py"]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def _files():
    for p in FORECAST_SIDE:
        yield from ([p] if p.is_file() else p.rglob("*.py"))


def test_forecasting_code_never_imports_regime_labels():
    for f in _files():
        assert "src.evaluation.events" not in _imports(f), f


def test_reported_values_only_used_by_report():
    users = [p for p in SRC.rglob("*.py") if "dissertation_reported_values" in p.read_text(encoding="utf-8")]
    assert [p.name for p in users] == ["report.py"]
