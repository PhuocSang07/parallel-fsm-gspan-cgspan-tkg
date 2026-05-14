"""Parallel gSpan: task-parallel and data-parallel variants.

Two strategies share this module:

  - `gspan_task_parallel`: partition over frequent 1-edge seeds, each worker
    recurses on its seed against the worker-local full DB.
  - `gspan_data_parallel`: partition graph DB into shards, mine each at a
    lowered minsup, union candidates, re-verify global support on full DB.

Both return the same canonical pattern set as sequential `gspan()`.

Callers MUST guard pool entrypoints with `if __name__ == "__main__":`
on Windows. Worker tasks defined here are top-level (picklable by `spawn`).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

from src.common.graph import Graph
from src.common.parallel_utils import get_worker_db, make_pool
from src.dfs.canonical_test import is_min
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import ProjDB, ProjEntry, support_of
from src.gspan.extensions import enumerate_extensions
from src.gspan.gspan import FreqPattern, gspan
from src.gspan.seed_generation import (
    _edge_key,
    frequent_one_edge_seeds,
    frequent_vertex_seeds,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared mining core (returns list, no shared-state mutation)
# ─────────────────────────────────────────────────────────────────────────────


def _mine_subtree(
    dfs_code: List[DFSEdge],
    proj_db: ProjDB,
    gmap: Dict[int, Graph],
    minsup: int,
    max_edges: Optional[int],
) -> List[FreqPattern]:
    """Recursive mining that returns its results instead of mutating a buffer."""
    out: List[FreqPattern] = []
    if not is_min(dfs_code):
        return out

    sup = support_of(proj_db)
    gids = sorted({e.gid for e in proj_db})
    out.append(FreqPattern(list(dfs_code), sup, gids))

    if max_edges is not None and len(dfs_code) >= max_edges:
        return out

    for new_edge, new_pdb in enumerate_extensions(dfs_code, proj_db, gmap):
        if support_of(new_pdb) >= minsup:
            out.extend(
                _mine_subtree(dfs_code + [new_edge], new_pdb, gmap, minsup, max_edges)
            )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Task-parallel
# ─────────────────────────────────────────────────────────────────────────────


def _task_mine_seed(
    args: Tuple[List[DFSEdge], ProjDB, int, Optional[int]],
) -> List[FreqPattern]:
    """Worker: mine the subtree rooted at one 1-edge seed."""
    dfs_code, proj_db, minsup, max_edges = args
    graphs = get_worker_db()
    gmap = {g.gid: g for g in graphs}
    return _mine_subtree(dfs_code, proj_db, gmap, minsup, max_edges)


def gspan_task_parallel(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    include_single_vertices: bool = True,
) -> List[FreqPattern]:
    """Task-parallel gSpan: one task per frequent 1-edge seed."""
    if workers <= 1:
        return gspan(graphs, minsup, max_edges, include_single_vertices)

    results: List[FreqPattern] = []

    if include_single_vertices:
        for lbl, sup, gids in frequent_vertex_seeds(graphs, minsup):
            results.append(FreqPattern([], sup, gids, vertex_label=lbl))

    seeds = frequent_one_edge_seeds(graphs, minsup)
    if not seeds:
        return results

    tasks = [(dfs_code, pdb, minsup, max_edges) for dfs_code, pdb in seeds]

    with make_pool(workers, graphs) as pool:
        for per_seed in pool.imap_unordered(_task_mine_seed, tasks):
            results.extend(per_seed)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Data-parallel
# ─────────────────────────────────────────────────────────────────────────────


def _chunk(graphs: List[Graph], k: int) -> List[List[Graph]]:
    k = max(1, min(k, len(graphs)))
    size = math.ceil(len(graphs) / k)
    return [graphs[i : i + size] for i in range(0, len(graphs), size)]


def _data_mine_shard(
    args: Tuple[List[Graph], int, Optional[int]],
) -> List[List[DFSEdge]]:
    """Worker: mine local DFS codes (≥1-edge) on a shard at lowered minsup."""
    shard, local_minsup, max_edges = args
    patterns = gspan(shard, local_minsup, max_edges, include_single_vertices=False)
    return [p.dfs_code for p in patterns]


def _verify_pattern(
    dfs_code: List[DFSEdge],
) -> Optional[Tuple[List[DFSEdge], int, List[int]]]:
    """Worker: rebuild projected DB on full DB; return (code, sup, gids)."""
    graphs = get_worker_db()
    gmap = {g.gid: g for g in graphs}

    # Bootstrap projected DB for the first edge of `dfs_code`
    first = dfs_code[0]
    pdb: ProjDB = []
    for g in graphs:
        for u, v, elabel in g.edges():
            lu = g.vertices[u]
            lv = g.vertices[v]
            key = _edge_key(lu, elabel, lv)
            if key != first:
                continue
            # orient embedding so emb[0] is the frm-label vertex
            if lu == first.frm_label:
                pdb.append(ProjEntry(g.gid, (u, v)))
            else:
                pdb.append(ProjEntry(g.gid, (v, u)))

    # Walk remaining edges: for each, find the extension whose dfs_edge matches
    prefix: List[DFSEdge] = [first]
    for target in dfs_code[1:]:
        matched_pdb: Optional[ProjDB] = None
        for new_edge, new_pdb in enumerate_extensions(prefix, pdb, gmap):
            if new_edge == target:
                matched_pdb = new_pdb
                break
        if matched_pdb is None:
            return None
        pdb = matched_pdb
        prefix.append(target)

    sup = support_of(pdb)
    gids = sorted({e.gid for e in pdb})
    return (dfs_code, sup, gids)


def gspan_data_parallel(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
    workers: int = 4,
    local_minsup_ratio: float = 0.5,
    include_single_vertices: bool = True,
) -> List[FreqPattern]:
    """Data-parallel gSpan: 3-phase (local mine → union → global verify)."""
    if workers <= 1:
        return gspan(graphs, minsup, max_edges, include_single_vertices)

    results: List[FreqPattern] = []

    # 1-vertex patterns: sequential scan over full DB (cheap).
    if include_single_vertices:
        for lbl, sup, gids in frequent_vertex_seeds(graphs, minsup):
            results.append(FreqPattern([], sup, gids, vertex_label=lbl))

    shards = _chunk(graphs, workers)
    # Conservative local threshold; ratio tunable.
    local_minsup = max(
        1,
        math.ceil(local_minsup_ratio * minsup * len(shards[0]) / len(graphs)),
    )

    with make_pool(workers, graphs) as pool:
        # Phase A — local mine
        shard_tasks = [(shard, local_minsup, max_edges) for shard in shards]
        local_codes: List[List[DFSEdge]] = []
        for per_shard in pool.imap_unordered(_data_mine_shard, shard_tasks):
            local_codes.extend(per_shard)

        # Phase B — candidate union (dedupe by tuple key)
        seen: Set[Tuple[DFSEdge, ...]] = set()
        candidates: List[List[DFSEdge]] = []
        for code in local_codes:
            key = tuple(code)
            if key not in seen:
                seen.add(key)
                candidates.append(code)

        # Phase C — global verify (parallel over candidates)
        if candidates:
            for verified in pool.imap_unordered(_verify_pattern, candidates):
                if verified is None:
                    continue
                code, sup, gids = verified
                if sup >= minsup:
                    results.append(FreqPattern(list(code), sup, gids))

    return results
