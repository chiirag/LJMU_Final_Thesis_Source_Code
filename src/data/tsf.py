"""Parser for the Monash ``.tsf`` time-series format.

Format summary (Godahewa et al., 2021)::

    # comments
    @relation <name>
    @attribute <name> <string|numeric|date>
    @frequency <weekly|monthly|...>
    @horizon <int>
    @missing <true|false>
    @equallength <true|false>
    @data
    <attr1>:<attr2>:...:<v1,v2,...>

Missing values are written as ``?``. Series identifiers and file ordering are retained.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass
class TSFData:
    attributes: list[tuple[str, str]]
    frequency: str | None
    horizon: int | None
    contains_missing: bool | None
    equal_length: bool | None
    series_attrs: list[dict]
    values: list[np.ndarray]
    meta: dict = field(default_factory=dict)

    @property
    def n_series(self) -> int:
        return len(self.values)

    def ids(self) -> list[str]:
        key = self.attributes[0][0] if self.attributes else None
        return [str(a.get(key, i)) for i, a in enumerate(self.series_attrs)]


def _parse_value(token: str, kind: str):
    if kind == "numeric":
        return float(token)
    if kind == "date":
        for fmt in ("%Y-%m-%d %H-%M-%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(token, fmt)
            except ValueError:
                continue
        raise ValueError(f"Unrecognised date '{token}'")
    return token


def read_tsf(path: str | Path, encoding: str = "cp1252") -> TSFData:
    path = Path(path)
    attributes: list[tuple[str, str]] = []
    frequency = horizon = contains_missing = equal_length = None
    series_attrs: list[dict] = []
    values: list[np.ndarray] = []
    in_data = False
    with open(path, "r", encoding=encoding) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if not line.startswith("@"):
                    raise ValueError(f"Unexpected header line in {path.name}: {line[:60]}")
                parts = line.split()
                tag = parts[0].lower()
                if tag == "@attribute":
                    attributes.append((parts[1], parts[2].lower()))
                elif tag == "@frequency":
                    frequency = parts[1]
                elif tag == "@horizon":
                    horizon = int(parts[1])
                elif tag == "@missing":
                    contains_missing = parts[1].lower() == "true"
                elif tag == "@equallength":
                    equal_length = parts[1].lower() == "true"
                elif tag == "@data":
                    in_data = True
                continue
            fields = line.split(":")
            if len(fields) != len(attributes) + 1:
                # dates may contain ':' in some releases; rejoin the trailing date tokens
                head = fields[: len(attributes) - 1]
                tail = fields[len(attributes) - 1:]
                fields = head + [":".join(tail[:-1]), tail[-1]]
            attrs = {name: _parse_value(tok, kind) for (name, kind), tok in zip(attributes, fields[:-1])}
            tokens = fields[-1].split(",")
            arr = np.array([np.nan if t.strip() == "?" else float(t) for t in tokens], dtype=np.float64)
            series_attrs.append(attrs)
            values.append(arr)
    if not in_data:
        raise ValueError(f"No @data section found in {path}")
    return TSFData(attributes, frequency, horizon, contains_missing, equal_length, series_attrs, values,
                   meta={"path": str(path)})
