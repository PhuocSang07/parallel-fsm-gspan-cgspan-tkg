"""Canonical Graph Hash Table (CGHT) for cgSpan.

Stores patterns (as DFS codes) indexed by their support set.
Used to detect whether a newly found frequent pattern is closed:
a pattern P is closed if no proper supergraph Q exists with sup(Q) = sup(P).

The CGHT enables early termination during the DFS search.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

from src.dfs.dfs_edge import DFSEdge

# key: frozenset of graph-ids (the support set)
# value: list of DFS codes that have exactly this support set
_Table = Dict[FrozenSet[int], List[List[DFSEdge]]]


class CGHT:
    def __init__(self) -> None:
        self._table: _Table = {}

    def insert(self, dfs_code: List[DFSEdge], gids: List[int]) -> None:
        key = frozenset(gids)
        self._table.setdefault(key, []).append(list(dfs_code))

    def has_supergraph_with_same_support(
        self, dfs_code: List[DFSEdge], gids: List[int]
    ) -> bool:
        """Return True if a stored pattern is a proper supergraph of dfs_code
        and has the exact same support set."""
        key = frozenset(gids)
        candidates = self._table.get(key, [])
        if not candidates:
            return False
        from src.cgspan._iso import is_subgraph_code
        for stored in candidates:
            if len(stored) > len(dfs_code):
                if is_subgraph_code(dfs_code, stored):
                    return True
        return False
