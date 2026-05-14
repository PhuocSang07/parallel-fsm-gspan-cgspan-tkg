"""Projected database: per-graph embeddings for a given DFS code prefix.

An embedding maps DFS vertex id → actual vertex id in the graph.
A projected database entry is (graph_id, embedding).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, NamedTuple, Tuple

# embedding[dfs_vid] = actual_vid
Embedding = Tuple[int, ...]  # index = dfs vertex id, value = actual vertex id


class ProjEntry(NamedTuple):
    gid: int
    emb: Embedding  # emb[dfs_vid] = actual_vid


ProjDB = List[ProjEntry]


def support_of(proj_db: ProjDB) -> int:
    """Number of distinct graph IDs in the projected database."""
    return len({e.gid for e in proj_db})


def group_by_gid(proj_db: ProjDB) -> Dict[int, List[Embedding]]:
    result: Dict[int, List[Embedding]] = defaultdict(list)
    for entry in proj_db:
        result[entry.gid].append(entry.emb)
    return dict(result)
