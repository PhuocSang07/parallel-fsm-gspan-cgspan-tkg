"""DFS lexicographic order as defined in the gSpan paper.

Two edges e1=(i1,j1,...) and e2=(i2,j2,...):
  e1 < e2  iff
    j1 < j2
    OR j1==j2 AND i1 > i2   (backward/deeper-source first)
    OR j1==j2 AND i1==i2 AND frm_label1 < frm_label2
    OR ... edge_label ... to_label
"""

from src.dfs.dfs_edge import DFSEdge


def _key(e: DFSEdge):
    return (e.to, -e.frm, e.frm_label, e.edge_label, e.to_label)


def edge_less(e1: DFSEdge, e2: DFSEdge) -> bool:
    return _key(e1) < _key(e2)


def edge_leq(e1: DFSEdge, e2: DFSEdge) -> bool:
    return _key(e1) <= _key(e2)


def code_less(c1, c2) -> bool:
    for a, b in zip(c1, c2):
        if edge_less(a, b):
            return True
        if edge_less(b, a):
            return False
    return len(c1) < len(c2)
