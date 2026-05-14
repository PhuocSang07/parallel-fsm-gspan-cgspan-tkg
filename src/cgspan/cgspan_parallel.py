"""Parallel cgSpan: post-hoc closedness filter on parallel gSpan output.

Trade-off (locked in validation): parallel variants disable CGHT and
DFS-code-trie pruning that the sequential `cgspan()` uses. Both strategies
mine the FULL frequent set via `gspan_parallel`, then apply a global
closedness filter that matches sequential cgSpan's CGHT semantics:

  P is closed iff no proper graph-supergraph Q exists in the frequent set
  with frozenset(Q.gids) == frozenset(P.gids).

Reasoning: a supergraph Q of P satisfies Q.gids ⊆ P.gids by downward
closure; if |Q.gids| == |P.gids| then Q.gids == P.gids and Q subsumes P.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from src.cgspan._iso import is_subgraph_code
from src.cgspan.cgspan import ClosedPattern
from src.common.graph import Graph
from src.dfs.dfs_edge import DFSEdge
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel


CodeKey = Tuple[DFSEdge, ...]


def _filter_closed(
    freq_map: Dict[CodeKey, Tuple[int, List[int]]],
) -> List[ClosedPattern]:
    """Global closedness check matching cgSpan's CGHT semantics.

    Algorithm: bucket by gid-set; within each bucket check whether any
    longer pattern is a graph-supergraph of P.
    Sequential — fast for typical pattern counts (<10k); iso check is cheap
    on small DFS codes.
    """
    by_gids: Dict[frozenset, List[Tuple[CodeKey, int, List[int]]]] = defaultdict(list)
    for code, (sup, gids) in freq_map.items():
        by_gids[frozenset(gids)].append((code, sup, gids))

    closed: List[ClosedPattern] = []
    for _gid_set, group in by_gids.items():
        # Sort by code length ascending so we test each P against longer Q's
        group.sort(key=lambda x: len(x[0]))
        for i, (code, sup, gids) in enumerate(group):
            sub_code = list(code)
            is_closed = True
            for j in range(i + 1, len(group)):
                cand_code = list(group[j][0])
                if len(cand_code) <= len(sub_code):
                    continue
                if is_subgraph_code(sub_code, cand_code):
                    is_closed = False
                    break
            if is_closed:
                closed.append(ClosedPattern(sub_code, sup, gids))
    return closed


def _to_freq_map(patterns) -> Dict[CodeKey, Tuple[int, List[int]]]:
    """{code -> (support, gids)} for ≥1-edge patterns."""
    out: Dict[CodeKey, Tuple[int, List[int]]] = {}
    for p in patterns:
        if p.vertex_label is not None:
            continue
        out[tuple(p.dfs_code)] = (p.support, p.graph_ids)
    return out


def cgspan_task_parallel(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
) -> List[ClosedPattern]:
    """Task-parallel cgSpan: gSpan-task-parallel mine + closedness filter."""
    freq_patterns = gspan_task_parallel(
        graphs,
        minsup=minsup,
        max_edges=max_edges,
        workers=workers,
        include_single_vertices=False,
    )
    return _filter_closed(_to_freq_map(freq_patterns))


def cgspan_data_parallel(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    local_minsup_ratio: float = 0.5,
) -> List[ClosedPattern]:
    """Data-parallel cgSpan: gSpan-data-parallel mine + closedness filter."""
    freq_patterns = gspan_data_parallel(
        graphs,
        minsup=minsup,
        max_edges=max_edges,
        workers=workers,
        local_minsup_ratio=local_minsup_ratio,
        include_single_vertices=False,
    )
    return _filter_closed(_to_freq_map(freq_patterns))
