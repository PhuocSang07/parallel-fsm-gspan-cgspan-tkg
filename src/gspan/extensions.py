"""Right-most path extensions for gSpan.

Given the current DFS code and projected database, enumerate all valid
backward (rightmost vertex → ancestor) and forward (rightmost path vertex
→ new vertex) extensions, grouped by the resulting DFSEdge.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from src.common.graph import Graph
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import Embedding, ProjDB, ProjEntry
from src.dfs.right_most_path import rightmost_path


def enumerate_extensions(
    dfs_code: List[DFSEdge],
    proj_db: ProjDB,
    graphs: Dict[int, Graph],
) -> List[Tuple[DFSEdge, ProjDB]]:
    """Return list of (new_dfs_edge, new_proj_db) for all right-most extensions.

    Caller is responsible for checking support threshold and canonicality.
    """
    rm_path = rightmost_path(dfs_code)
    rm_dfs = rm_path[-1]
    next_dfs = rm_dfs + 1

    backward_map: Dict[DFSEdge, ProjDB] = defaultdict(list)
    forward_map: Dict[DFSEdge, ProjDB] = defaultdict(list)

    for entry in proj_db:
        g = graphs[entry.gid]
        emb = entry.emb
        rm_actual = emb[rm_dfs]
        covered = {(min(emb[e.frm], emb[e.to]), max(emb[e.frm], emb[e.to]))
                   for e in dfs_code}

        # backward extensions: rightmost vertex → each ancestor on rm path
        for anc_dfs in reversed(rm_path[:-1]):
            anc_actual = emb[anc_dfs]
            edge_key = (min(rm_actual, anc_actual), max(rm_actual, anc_actual))
            if g.has_edge(rm_actual, anc_actual) and edge_key not in covered:
                elabel = g.edge_label(rm_actual, anc_actual)
                new_edge = DFSEdge(
                    rm_dfs, anc_dfs,
                    g.vertices[rm_actual], elabel, g.vertices[anc_actual]
                )
                backward_map[new_edge].append(ProjEntry(entry.gid, emb))

        # forward extensions: each vertex on rm path → new (unmapped) neighbor
        actual_set = set(emb)
        for v_dfs in rm_path:
            v_actual = emb[v_dfs]
            lv = g.vertices[v_actual]
            for w_actual, elabel in sorted(g.neighbors(v_actual).items()):
                if w_actual not in actual_set:
                    lw = g.vertices[w_actual]
                    new_edge = DFSEdge(v_dfs, next_dfs, lv, elabel, lw)
                    new_emb = emb + (w_actual,)
                    forward_map[new_edge].append(ProjEntry(entry.gid, new_emb))

    result: List[Tuple[DFSEdge, ProjDB]] = []
    for new_edge in sorted(backward_map, key=lambda e: (e.to, -e.frm, e.frm_label, e.edge_label, e.to_label)):
        result.append((new_edge, backward_map[new_edge]))
    for new_edge in sorted(forward_map, key=lambda e: (e.to, -e.frm, e.frm_label, e.edge_label, e.to_label)):
        result.append((new_edge, forward_map[new_edge]))
    return result
