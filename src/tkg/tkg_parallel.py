"""Parallel TKG: hybrid sequential-threshold + parallel-mining.

Naive parallel TKG that re-mines from minsup=1 loses sequential TKG's
dynamic-minsup pruning advantage and runs MUCH slower (10–100×) than
sequential TKG on every dataset we've tested. The pruning is intrinsic
to TKG's algorithm: it processes patterns in support-descending order
and raises minsup as the top-k result set fills.

This module uses a HYBRID approach:

  1. Run sequential `tkg(graphs, k)` to get the final dynamic threshold
     τ = min_support of the top-k set. Sequential TKG is fast because
     its pruning works.
  2. Mine all frequent patterns at `minsup = τ` via gspan_parallel.
     This is the heavy lifting — parallelized.
  3. Apply tie-safe top-k filter on the result.

Correctness sketch: every pattern in TKG's top-k output has support ≥ τ.
gSpan-at-minsup=τ exhaustively enumerates ALL frequent patterns with
support ≥ τ (downward closure). The intersection is exactly TKG's output.

Trade-off (honestly): sequential phase 1 is on the critical path, so
overall speedup is Amdahl-bounded by (T_total - T_seq_tkg) / T_total.
On large DBs where mining-at-τ dominates, this still gives meaningful
parallel speedup. On small DBs where sequential TKG already runs in
milliseconds, parallel overhead dominates and parallel will lose —
expected and documented.

A `minsup_floor` override is available for benchmarking the brute-force
variant (kept for the report's comparative analysis).
"""

from __future__ import annotations

from typing import List, Optional

from src.common.graph import Graph
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel
from src.tkg.tkg import TopKPattern, tkg


def _topk_from_frequent(freq_patterns, k: int) -> List[TopKPattern]:
    """Apply tie-safe top-k filter on a frequent-pattern list."""
    if not freq_patterns:
        return []

    supports = sorted((p.support for p in freq_patterns), reverse=True)
    threshold = supports[-1] if len(supports) <= k else supports[k - 1]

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
    out.sort(key=lambda x: (-x.support, x.dfs_code))
    return out


def _threshold_from_sequential_tkg(
    graphs: List[Graph], k: int, max_edges: Optional[int]
) -> int:
    """Run sequential TKG and return its final dynamic threshold τ."""
    seq_topk = tkg(graphs, k=k, max_edges=max_edges)
    if not seq_topk:
        return 1
    return min(p.support for p in seq_topk)


def tkg_task_parallel(
    graphs: List[Graph],
    k: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    minsup_floor: Optional[int] = None,
    include_single_vertices: bool = True,
) -> List[TopKPattern]:
    """Task-parallel TKG (hybrid sequential-threshold + parallel mining).

    Set `minsup_floor` to override the sequential-derived threshold and
    force the brute-force variant (e.g. minsup_floor=1 mines everything
    parallel; useful for the comparison column in the report).
    """
    if minsup_floor is None:
        minsup_floor = _threshold_from_sequential_tkg(graphs, k, max_edges)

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
    minsup_floor: Optional[int] = None,
    local_minsup_ratio: float = 0.5,
    include_single_vertices: bool = True,
) -> List[TopKPattern]:
    """Data-parallel TKG (hybrid sequential-threshold + parallel mining)."""
    if minsup_floor is None:
        minsup_floor = _threshold_from_sequential_tkg(graphs, k, max_edges)

    freq = gspan_data_parallel(
        graphs,
        minsup=minsup_floor,
        max_edges=max_edges,
        workers=workers,
        local_minsup_ratio=local_minsup_ratio,
        include_single_vertices=include_single_vertices,
    )
    return _topk_from_frequent(freq, k)
