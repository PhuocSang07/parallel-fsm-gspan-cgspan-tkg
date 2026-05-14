"""Subgraph isomorphism check between two DFS-code-encoded graphs.

Used by CGHT to test the closed condition.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.dfs.dfs_edge import DFSEdge
from src.dfs.canonical_test import dfs_code_to_graph
from src.common.graph import Graph


def _graph_match(
    sub: Graph,
    sup: Graph,
    mapping: Dict[int, int],
    sub_vids: List[int],
    idx: int,
) -> bool:
    if idx == len(sub_vids):
        # verify all edges
        for u, v, elabel in sub.edges():
            mu, mv = mapping[u], mapping[v]
            if not sup.has_edge(mu, mv) or sup.edge_label(mu, mv) != elabel:
                return False
        return True

    sv = sub_vids[idx]
    slabel = sub.vertices[sv]
    for tv, tlabel in sup.vertices.items():
        if tlabel != slabel:
            continue
        if tv in mapping.values():
            continue
        mapping[sv] = tv
        if _graph_match(sub, sup, mapping, sub_vids, idx + 1):
            return True
        del mapping[sv]
    return False


def is_subgraph_code(
    sub_code: List[DFSEdge], sup_code: List[DFSEdge]
) -> bool:
    """True iff the graph encoded by sub_code is subgraph-isomorphic to sup_code."""
    sub = dfs_code_to_graph(sub_code)
    sup = dfs_code_to_graph(sup_code)
    if sub.num_vertices() > sup.num_vertices():
        return False
    if sub.num_edges() > sup.num_edges():
        return False
    sub_vids = list(sub.vertices.keys())
    return _graph_match(sub, sup, {}, sub_vids, 0)
