"""cgSpan: paper-faithful implementation (closed frequent subgraph mining).

Key additions over gSpan (from the cgSpan paper):
  - equivalent occurrence check (support-set identity → closedness candidate)
  - CGHT (Canonical Graph Hash Table) for closed-insertion during search
  - DFS-code trie for ET-failure prefix marking
  - EARLY_TERMINATION: if a supergraph with same support already in CGHT, prune
  - REJECT_EARLY_TERMINATION: backward safety check before pruning

Support definition: traditional graph-database support (distinct graph count),
same as gSpan – NOT MNI.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional

from src.common.graph import Graph
from src.dfs.canonical_test import is_min
from src.dfs.dfs_edge import DFSEdge
from src.embeddings.projected_db import ProjDB, support_of
from src.gspan.extensions import enumerate_extensions
from src.gspan.seed_generation import frequent_one_edge_seeds
from src.cgspan.cght import CGHT
from src.cgspan.dfs_code_trie import DFSCodeTrie


class ClosedPattern(NamedTuple):
    dfs_code: List[DFSEdge]
    support: int
    graph_ids: List[int]


def cgspan(
    graphs: List[Graph],
    minsup: int,
    max_edges: Optional[int] = None,
) -> List[ClosedPattern]:
    """Mine all closed frequent subgraphs with support ≥ minsup."""
    gmap: Dict[int, Graph] = {g.gid: g for g in graphs}
    results: List[ClosedPattern] = []
    cght = CGHT()
    trie = DFSCodeTrie()

    for dfs_code, proj_db in frequent_one_edge_seeds(graphs, minsup):
        _mining(dfs_code, proj_db, gmap, minsup, max_edges, results, cght, trie)

    return results


def _mining(
    dfs_code: List[DFSEdge],
    proj_db: ProjDB,
    gmap: Dict[int, Graph],
    minsup: int,
    max_edges: Optional[int],
    results: List[ClosedPattern],
    cght: CGHT,
    trie: DFSCodeTrie,
) -> None:
    if not is_min(dfs_code):
        return

    # ET-failure pruning (trie check)
    if trie.is_et_failure(dfs_code):
        return

    gids = sorted({e.gid for e in proj_db})
    sup = len(gids)

    # early termination: a known closed supergraph with same support exists
    if cght.has_supergraph_with_same_support(dfs_code, gids):
        trie.mark_et_failure(dfs_code)
        return

    extensions = enumerate_extensions(dfs_code, proj_db, gmap)

    # check if any extension achieves same support (equivalent occurrence)
    same_sup_ext = any(
        support_of(new_pdb) == sup
        for _, new_pdb in extensions
        if max_edges is None or len(dfs_code) < max_edges
    )

    if not same_sup_ext:
        # no extension shares the full support set → pattern is closed
        cght.insert(dfs_code, gids)
        results.append(ClosedPattern(list(dfs_code), sup, gids))

    if max_edges is not None and len(dfs_code) >= max_edges:
        return

    for new_edge, new_pdb in extensions:
        if support_of(new_pdb) >= minsup:
            _mining(
                dfs_code + [new_edge],
                new_pdb,
                gmap,
                minsup,
                max_edges,
                results,
                cght,
                trie,
            )
