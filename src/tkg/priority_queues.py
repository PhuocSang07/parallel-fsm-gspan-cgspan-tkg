"""QK and Qc priority queues for TKG.

QK  – current top-k result set, ordered by support descending.
      The weakest entry drives the dynamic minsup threshold.
Qc  – candidate frontier (patterns eligible for expansion), ordered
      by support descending so the most-promising is expanded first.
"""

from __future__ import annotations

import heapq
from typing import List, Tuple

from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import ProjDB


class QK:
    """Top-k result set.  Internally a min-heap keyed on support so we can
    efficiently find and evict the weakest entry."""

    def __init__(self, k: int) -> None:
        self.k = k
        # heap entries: (support, tiebreak, dfs_code, proj_db)
        # min-heap → root = smallest support (weakest)
        self._heap: List[Tuple[int, int, List[DFSEdge], ProjDB]] = []
        self._counter = 0

    def push(self, dfs_code: List[DFSEdge], proj_db: ProjDB, support: int) -> None:
        heapq.heappush(self._heap, (support, self._counter, list(dfs_code), proj_db))
        self._counter += 1
        if len(self._heap) > self.k:
            heapq.heappop(self._heap)  # remove weakest

    def min_support(self) -> int:
        """Current dynamic threshold: support of weakest top-k member."""
        if len(self._heap) < self.k:
            return 1  # not full yet: any support ≥ 1 qualifies
        return self._heap[0][0]

    def patterns(self):
        return sorted(self._heap, key=lambda x: (-x[0], x[1]))

    def __len__(self) -> int:
        return len(self._heap)


class Qc:
    """Candidate frontier, max-support-first (expand most promising first)."""

    def __init__(self) -> None:
        # max-heap via negated support
        self._heap: List[Tuple[int, int, List[DFSEdge], ProjDB]] = []
        self._counter = 0

    def push(self, dfs_code: List[DFSEdge], proj_db: ProjDB, support: int) -> None:
        heapq.heappush(self._heap, (-support, self._counter, list(dfs_code), proj_db))
        self._counter += 1

    def pop(self):
        """Return (support, dfs_code, proj_db) for the most-promising candidate."""
        if not self._heap:
            return None
        neg_sup, _, dfs_code, proj_db = heapq.heappop(self._heap)
        return -neg_sup, dfs_code, proj_db

    def __len__(self) -> int:
        return len(self._heap)
