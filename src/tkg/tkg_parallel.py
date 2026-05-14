"""Parallel TKG: task-parallel and data-parallel variants.

Strategy (matches validation decision): mine the full frequent pattern set
via `gspan_parallel` at a low minsup floor, then keep the top-k by support
with tie-safe inclusion (all patterns with support ≥ threshold[k]).

This LOSES sequential TKG's dynamic-minsup pruning advantage. Expect lower
speedup than gSpan — documented in the report as an expected finding, not
a failure.

Brute-force minsup=1 is correct (downward closure: every top-k pattern is
reachable at any minsup ≤ threshold[k]) but expensive on large DBs. We
accept the trade-off for parallel variants; sequential TKG remains the
fast path.
"""

from __future__ import annotations

from typing import List, Optional

from src.common.graph import Graph
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel
from src.tkg.tkg import TopKPattern


def _topk_from_frequent(freq_patterns, k: int) -> List[TopKPattern]:
    """Apply tie-safe top-k filter on a frequent-pattern list."""
    if not freq_patterns:
        return []

    supports = sorted((p.support for p in freq_patterns), reverse=True)
    if len(supports) <= k:
        threshold = supports[-1]
    else:
        threshold = supports[k - 1]

    out: List[TopKPattern] = []
    for p in freq_patterns:
        if p.support >= threshold:
            out.append(
                TopKPattern(
                    list(p.dfs_code),
                    p.support,
                    list(p.graph_ids),
                    vertex_label=p.vertex_label,
                )
            )
    # Stable order matching sequential `tkg()` final sort
    out.sort(key=lambda p: (-p.support, p.dfs_code))
    return out


def tkg_task_parallel(
    graphs: List[Graph],
    k: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    minsup_floor: int = 1,
    include_single_vertices: bool = True,
) -> List[TopKPattern]:
    """Task-parallel TKG: gSpan-task-parallel mine + top-k tie-safe filter."""
    freq = gspan_task_parallel(
        graphs,
        minsup=minsup_floor,
        max_edges=max_edges,
        workers=workers,
        include_single_vertices=include_single_vertices,
    )
    return _topk_from_frequent(freq, k)


def tkg_data_parallel(
    graphs: List[Graph],
    k: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    minsup_floor: int = 1,
    local_minsup_ratio: float = 0.5,
    include_single_vertices: bool = True,
) -> List[TopKPattern]:
    """Data-parallel TKG: gSpan-data-parallel mine + top-k tie-safe filter."""
    freq = gspan_data_parallel(
        graphs,
        minsup=minsup_floor,
        max_edges=max_edges,
        workers=workers,
        local_minsup_ratio=local_minsup_ratio,
        include_single_vertices=include_single_vertices,
    )
    return _topk_from_frequent(freq, k)
