"""gSpan: paper-faithful implementation.

Key components (from Yan & Han 2002):
  - minimum DFS code (canonical form via is_min)
  - right-most path backward/forward extensions
  - projected database (per-graph embeddings)
  - recursive SUBGRAPH_MINING

Single-vertex patterns (0-edge) are included as the first level, consistent
with SPMF's gSpan output format.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional

from src.common.graph import Graph
from src.dfs.canonical_test import is_min
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import ProjDB, support_of
from src.gspan.extensions import enumerate_extensions
from src.gspan.seed_generation import frequent_one_edge_seeds, frequent_vertex_seeds


class FreqPattern(NamedTuple):
    dfs_code: List[DFSEdge]   # empty list for single-vertex patterns
    support: int
    graph_ids: List[int]
    vertex_label: Optional[str] = None  # set for single-vertex patterns only


def gspan(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
    include_single_vertices: bool = True,
) -> List[FreqPattern]:
    """Mine all frequent subgraphs with graph-database support ≥ minsup."""
    gmap: Dict[int, Graph] = {g.gid: g for g in graphs}
    results: List[FreqPattern] = []

    if include_single_vertices:
        for lbl, sup, gids in frequent_vertex_seeds(graphs, minsup):
            results.append(FreqPattern([], sup, gids, vertex_label=lbl))

    for dfs_code, proj_db in frequent_one_edge_seeds(graphs, minsup):
        _subgraph_mining(dfs_code, proj_db, gmap, minsup, max_edges, results)

    return results


def _subgraph_mining(
    dfs_code: List[DFSEdge],
    proj_db: ProjDB,
    gmap: Dict[int, Graph],
    minsup: int,
    max_edges: Optional[int],
    results: List[FreqPattern],
) -> None:
    if not is_min(dfs_code):
        return

    sup = support_of(proj_db)
    gids = sorted({e.gid for e in proj_db})
    results.append(FreqPattern(list(dfs_code), sup, gids))

    if max_edges is not None and len(dfs_code) >= max_edges:
        return

    for new_edge, new_proj_db in enumerate_extensions(dfs_code, proj_db, gmap):
        if support_of(new_proj_db) >= minsup:
            _subgraph_mining(
                dfs_code + [new_edge],
                new_proj_db,
                gmap,
                minsup,
                max_edges,
                results,
            )
