from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, Tuple


@dataclass
class Graph:
    gid: int
    _vertices: Dict[int, str] = field(default_factory=dict)
    _adj: Dict[int, Dict[int, str]] = field(default_factory=dict)

    @property
    def vertices(self) -> Dict[int, str]:
        return self._vertices

    def add_vertex(self, vid: int, label: str) -> None:
        self._vertices[vid] = label
        self._adj.setdefault(vid, {})

    def add_edge(self, u: int, v: int, label: str) -> None:
        self._adj.setdefault(u, {})[v] = label
        self._adj.setdefault(v, {})[u] = label

    def neighbors(self, v: int) -> Dict[int, str]:
        return self._adj.get(v, {})

    def has_edge(self, u: int, v: int) -> bool:
        return v in self._adj.get(u, {})

    def edge_label(self, u: int, v: int) -> str:
        return self._adj[u][v]

    def num_vertices(self) -> int:
        return len(self._vertices)

    def num_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    def edges(self) -> Iterator[Tuple[int, int, str]]:
        seen = set()
        for u, nbrs in self._adj.items():
            for v, lbl in nbrs.items():
                key = (min(u, v), max(u, v))
                if key not in seen:
                    seen.add(key)
                    yield u, v, lbl
