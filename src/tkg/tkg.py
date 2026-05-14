"""TKG: Top-K frequent subGraph mining, paper-faithful implementation.

Key components (from the TKG paper, Fournier-Viger et al.):
  - QK: dynamic top-k result set (drives minsup threshold)
  - Qc: candidate frontier (expand most-promising first)
  - dynamic minsup_internal: raised as QK fills up
  - canonical form from gSpan machinery (is_min, right-most-path extensions)
  - tie-preserving output: all patterns with support ≥ threshold[k]

Support definition: same as gSpan (distinct graph count).
Single-vertex patterns (0-edge) are included as candidates, consistent with
SPMF's TKG.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional

from src.common.graph import Graph
from src.dfs.canonical_test import is_min
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import ProjDB, support_of
from src.gspan.extensions import enumerate_extensions
from src.gspan.seed_generation import frequent_one_edge_seeds, frequent_vertex_seeds
from src.tkg.priority_queues import QK, Qc


class TopKPattern(NamedTuple):
    dfs_code: List[DFSEdge]
    support: int
    graph_ids: List[int]
    vertex_label: Optional[str] = None  # single-vertex patterns only


def tkg(
    graphs: List[Graph],
    k: int,
    max_edges: Optional[int] = None,
    include_single_vertices: bool = True,
) -> List[TopKPattern]:
    """Mine top-k frequent subgraphs (tie-safe, including single-vertex patterns)."""
    gmap: Dict[int, Graph] = {g.gid: g for g in graphs}
    qk: QK = QK(k)
    qc: Qc = Qc()

    # Insert all single-vertex patterns directly into QK (they have no extensions)
    vertex_results: List[TopKPattern] = []
    if include_single_vertices:
        for lbl, sup, gids in frequent_vertex_seeds(graphs, minsup=1):
            vertex_results.append(TopKPattern([], sup, gids, vertex_label=lbl))
            qk.push([], None, sup)

    # Seed Qc with all 1-edge patterns at minsup=1
    for dfs_code, proj_db in frequent_one_edge_seeds(graphs, minsup=1):
        sup = support_of(proj_db)
        qc.push(dfs_code, proj_db, sup)

    # Main loop: expand candidates from Qc
    edge_results: List[TopKPattern] = []
    seen_codes: set = set()  # dedup: same DFS code can arrive via multiple expansion paths
    while len(qc) > 0:
        item = qc.pop()
        if item is None:
            break
        sup, dfs_code, proj_db = item

        minsup_internal = qk.min_support()
        if sup < minsup_internal:
            continue

        if not is_min(dfs_code):
            continue

        code_key = tuple(dfs_code)  # DFSEdge is NamedTuple → hashable
        if code_key in seen_codes:
            continue
        seen_codes.add(code_key)

        gids = sorted({e.gid for e in proj_db})
        qk.push(dfs_code, proj_db, sup)
        edge_results.append(TopKPattern(list(dfs_code), sup, gids))

        if max_edges is not None and len(dfs_code) >= max_edges:
            continue

        minsup_internal = qk.min_support()
        for new_edge, new_pdb in enumerate_extensions(dfs_code, proj_db, gmap):
            new_sup = support_of(new_pdb)
            if new_sup >= minsup_internal:
                qc.push(dfs_code + [new_edge], new_pdb, new_sup)

    threshold = qk.min_support()

    # Collect tie-safe output: vertex patterns + edge patterns above threshold
    results: List[TopKPattern] = []
    if include_single_vertices:
        for vp in vertex_results:
            if vp.support >= threshold:
                results.append(vp)

    for ep in edge_results:
        if ep.support >= threshold:
            results.append(ep)

    results.sort(key=lambda p: (-p.support, p.dfs_code))
    return results
