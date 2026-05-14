"""Generate frequent 1-vertex and 1-edge seeds to bootstrap gSpan search."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from src.common.graph import Graph
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import Embedding, ProjDB, ProjEntry, support_of


def frequent_vertex_seeds(
    graphs: List[Graph], minsup: int
) -> List[Tuple[str, int, List[int]]]:
    """Return (vertex_label, support, sorted_gids) for all frequent vertex labels."""
    label_gids: Dict[str, set] = defaultdict(set)
    for g in graphs:
        for lbl in g.vertices.values():
            label_gids[lbl].add(g.gid)
    result = []
    for lbl in sorted(label_gids):
        gids = sorted(label_gids[lbl])
        if len(gids) >= minsup:
            result.append((lbl, len(gids), gids))
    return result


def _edge_key(lu: str, elabel: str, lv: str) -> DFSEdge:
    """Canonical 1-edge DFS code: smaller vertex label first."""
    if lu <= lv:
        return DFSEdge(0, 1, lu, elabel, lv)
    return DFSEdge(0, 1, lv, elabel, lu)


def frequent_one_edge_seeds(
    graphs: List[Graph], minsup: int
) -> List[Tuple[List[DFSEdge], ProjDB]]:
    """Return all frequent 1-edge DFS codes with their projected databases."""
    proj: Dict[DFSEdge, ProjDB] = defaultdict(list)

    for g in graphs:
        seen_in_graph: Dict[DFSEdge, List[Embedding]] = defaultdict(list)
        for u, v, elabel in g.edges():
            lu, lv = g.vertices[u], g.vertices[v]
            key = _edge_key(lu, elabel, lv)
            if key.frm_label == lu:
                seen_in_graph[key].append((u, v))
            else:
                seen_in_graph[key].append((v, u))
        for dfs_edge, embs in seen_in_graph.items():
            for emb in embs:
                proj[dfs_edge].append(ProjEntry(g.gid, emb))

    seeds = []
    for dfs_edge in sorted(proj, key=lambda e: (e.to, -e.frm, e.frm_label, e.edge_label, e.to_label)):
        pdb = proj[dfs_edge]
        if support_of(pdb) >= minsup:
            seeds.append(([dfs_edge], pdb))
    return seeds
