"""is_min(): check whether a DFS code is the minimum DFS code for its graph.

Algorithm (gSpan paper §3.3):
  Reconstruct graph G from the DFS code, then build the minimum DFS code of G
  from scratch by tracking all "active embeddings" (isomorphic mappings) and
  at every step selecting the lexicographically smallest valid extension.
  If the result equals the input code → canonical.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.common.graph import Graph
from src.dfs.dfs_edge import DFSEdge
from src.dfs.dfs_order import _key
from src.dfs.right_most_path import rightmost_path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def dfs_code_to_graph(dfs_code: List[DFSEdge]) -> Graph:
    g = Graph(gid=-1)
    for e in dfs_code:
        if e.frm not in g.vertices:
            g.add_vertex(e.frm, e.frm_label)
        if e.to not in g.vertices:
            g.add_vertex(e.to, e.to_label)
        if not g.has_edge(e.frm, e.to):
            g.add_edge(e.frm, e.to, e.edge_label)
    return g


# An embedding is a dict  dfs_id -> actual_vertex_id
Embedding = Dict[int, int]

# State: (code_so_far, dfs_to_actual, actual_to_dfs)
State = Tuple[List[DFSEdge], Dict[int, int], Dict[int, int]]


def _covered_edges(code: List[DFSEdge], d2a: Dict[int, int]):
    return {(min(d2a[e.frm], d2a[e.to]), max(d2a[e.frm], d2a[e.to])) for e in code}


def _extensions(graph: Graph, code: List[DFSEdge], d2a: Dict[int, int], a2d: Dict[int, int]):
    """Yield (DFSEdge, new_actual_vertex_or_None) for all valid extensions."""
    rm_path = rightmost_path(code)
    rm_dfs = rm_path[-1]
    rm_actual = d2a[rm_dfs]
    next_dfs = max(d2a) + 1
    covered = _covered_edges(code, d2a)

    # backward: rightmost vertex → ancestor on rightmost path
    for anc_dfs in reversed(rm_path[:-1]):
        anc_actual = d2a[anc_dfs]
        key = (min(rm_actual, anc_actual), max(rm_actual, anc_actual))
        if graph.has_edge(rm_actual, anc_actual) and key not in covered:
            elabel = graph.edge_label(rm_actual, anc_actual)
            yield DFSEdge(rm_dfs, anc_dfs,
                          graph.vertices[rm_actual], elabel,
                          graph.vertices[anc_actual]), None

    # forward: each vertex on rightmost path → new vertex
    for v_dfs in rm_path:
        v_actual = d2a[v_dfs]
        lv = graph.vertices[v_actual]
        for w_actual, elabel in sorted(graph.neighbors(v_actual).items()):
            if w_actual not in a2d:
                lw = graph.vertices[w_actual]
                yield DFSEdge(v_dfs, next_dfs, lv, elabel, lw), w_actual


# ---------------------------------------------------------------------------
# minimum DFS code by multi-state search
# ---------------------------------------------------------------------------

def min_dfs_code_of(graph: Graph) -> List[DFSEdge]:
    """Return the minimum DFS code (canonical form) for *graph*."""
    if graph.num_vertices() == 0:
        return []

    # Seed: all possible first edges (both directions of every edge)
    active: List[State] = []
    min_first: Optional[DFSEdge] = None

    for u in sorted(graph.vertices):
        lu = graph.vertices[u]
        for v, elabel in sorted(graph.neighbors(u).items()):
            lv = graph.vertices[v]
            e = DFSEdge(0, 1, lu, elabel, lv)
            if min_first is None or _key(e) < _key(min_first):
                min_first = e

    if min_first is None:
        # single-vertex graph – no edges
        return []

    for u in sorted(graph.vertices):
        lu = graph.vertices[u]
        for v, elabel in sorted(graph.neighbors(u).items()):
            lv = graph.vertices[v]
            e = DFSEdge(0, 1, lu, elabel, lv)
            if e == min_first:
                active.append(([e], {0: u, 1: v}, {u: 0, v: 1}))

    # Extend step by step
    while True:
        # Collect all candidate extensions across all active states
        min_ext: Optional[DFSEdge] = None
        for code, d2a, a2d in active:
            for ext_edge, _ in _extensions(graph, code, d2a, a2d):
                if min_ext is None or _key(ext_edge) < _key(min_ext):
                    min_ext = ext_edge

        if min_ext is None:
            break  # all active states are complete

        # Advance only states that can produce min_ext
        new_active: List[State] = []
        for code, d2a, a2d in active:
            for ext_edge, w_actual in _extensions(graph, code, d2a, a2d):
                if ext_edge == min_ext:
                    if ext_edge.is_backward:
                        new_active.append((code + [ext_edge], d2a, a2d))
                    else:  # forward
                        next_dfs = max(d2a) + 1
                        nd2a = {**d2a, next_dfs: w_actual}
                        na2d = {**a2d, w_actual: next_dfs}
                        new_active.append((code + [ext_edge], nd2a, na2d))

        active = new_active

    return active[0][0] if active else []


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def is_min(dfs_code: List[DFSEdge]) -> bool:
    """Return True iff *dfs_code* is the minimum DFS code for its graph."""
    if not dfs_code:
        return True
    graph = dfs_code_to_graph(dfs_code)
    min_code = min_dfs_code_of(graph)
    return list(dfs_code) == min_code
