"""M5 grouped hierarchy (Table D.1): 12 levels and 42,840 nodes, as a sparse summing matrix."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

M5_LEVELS: list[tuple[int, str, list[str]]] = [
    (1, "All sales", []),
    (2, "State", ["state_id"]),
    (3, "Store", ["store_id"]),
    (4, "Category", ["cat_id"]),
    (5, "Department", ["dept_id"]),
    (6, "State x category", ["state_id", "cat_id"]),
    (7, "State x department", ["state_id", "dept_id"]),
    (8, "Store x category", ["store_id", "cat_id"]),
    (9, "Store x department", ["store_id", "dept_id"]),
    (10, "Item", ["item_id"]),
    (11, "Item x state", ["item_id", "state_id"]),
    (12, "Item x store", ["item_id", "store_id"]),
]

EXPECTED_NODE_COUNTS = {1: 1, 2: 3, 3: 10, 4: 3, 5: 7, 6: 9, 7: 21, 8: 30, 9: 70, 10: 3049, 11: 9147, 12: 30490}


@dataclass
class Hierarchy:
    S: sparse.csr_matrix          # (n_nodes, n_bottom) 0/1 summing matrix
    nodes: pd.DataFrame           # columns: level, level_name, node_id
    level_of_node: np.ndarray

    @property
    def n_nodes(self) -> int:
        return self.S.shape[0]

    def aggregate(self, bottom: np.ndarray) -> np.ndarray:
        """Aggregate a (n_bottom, ...) array to all nodes; NaN-safe only when inputs are finite."""
        flat = bottom.reshape(bottom.shape[0], -1)
        out = self.S @ flat
        return np.asarray(out).reshape((self.S.shape[0],) + bottom.shape[1:])

    def node_counts(self) -> pd.DataFrame:
        c = self.nodes.groupby(["level", "level_name"]).size().rename("nodes").reset_index()
        c["expected"] = c["level"].map(EXPECTED_NODE_COUNTS)
        return c


def build_m5_hierarchy(meta: pd.DataFrame, validate: bool = True) -> Hierarchy:
    blocks, node_frames = [], []
    n = len(meta)
    cols = np.arange(n)
    for level, name, keys in M5_LEVELS:
        if keys:
            key = meta[keys].astype(str).agg("__".join, axis=1)
        else:
            key = pd.Series(["Total"] * n)
        codes, uniques = pd.factorize(key, sort=True)
        mat = sparse.csr_matrix((np.ones(n, dtype=np.float64), (codes, cols)), shape=(len(uniques), n))
        blocks.append(mat)
        node_frames.append(pd.DataFrame({"level": level, "level_name": name, "node_id": np.asarray(uniques)}))
    S = sparse.vstack(blocks).tocsr()
    nodes = pd.concat(node_frames, ignore_index=True)
    h = Hierarchy(S=S, nodes=nodes, level_of_node=nodes["level"].to_numpy())
    if validate and n == 30490:
        counts = h.node_counts()
        bad = counts[counts["nodes"] != counts["expected"]]
        if len(bad):
            raise ValueError(f"M5 hierarchy node counts differ from Table D.1:\n{bad}")
        if h.n_nodes != 42840:
            raise ValueError(f"Expected 42,840 nodes, built {h.n_nodes}")
    return h
