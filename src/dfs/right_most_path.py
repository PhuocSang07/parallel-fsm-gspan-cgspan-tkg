"""Rightmost path utilities for a DFS code."""

from typing import List

from src.dfs.dfs_edge import DFSEdge


def rightmost_vertex(dfs_code: List[DFSEdge]) -> int:
    if not dfs_code:
        return -1
    return max(max(e.frm, e.to) for e in dfs_code)


def rightmost_path(dfs_code: List[DFSEdge]) -> List[int]:
    """Return DFS vertex IDs on the rightmost path, root first (index 0).

    The rightmost path is the path from root (DFS id 0) to the rightmost
    (highest-numbered) DFS vertex, following only forward edges.
    """
    if not dfs_code:
        return []
    rm = rightmost_vertex(dfs_code)
    path = [rm]
    cur = rm
    while cur != 0:
        for e in reversed(dfs_code):
            if e.is_forward and e.to == cur:
                path.append(e.frm)
                cur = e.frm
                break
    path.reverse()
    return path
