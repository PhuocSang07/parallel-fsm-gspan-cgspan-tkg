from typing import NamedTuple


class DFSEdge(NamedTuple):
    """5-tuple (frm, to, frm_label, edge_label, to_label).

    forward edge: frm < to  (to is a newly discovered DFS vertex)
    backward edge: frm > to (to is an ancestor already in DFS tree)
    """

    frm: int
    to: int
    frm_label: str
    edge_label: str
    to_label: str

    @property
    def is_forward(self) -> bool:
        return self.frm < self.to

    @property
    def is_backward(self) -> bool:
        return self.frm > self.to
