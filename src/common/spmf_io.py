from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

from src.common.graph import Graph

GraphDB = List[Graph]


def parse_spmf_graphs(text: str) -> GraphDB:
    graphs: GraphDB = []
    current: Graph | None = None
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "t":
            if current is not None:
                graphs.append(current)
            gid = int(parts[2])
            current = Graph(gid=gid)
        elif tag == "v":
            if current is None:
                raise ValueError("vertex before graph header")
            current.add_vertex(int(parts[1]), str(parts[2]))
        elif tag == "e":
            if current is None:
                raise ValueError("edge before graph header")
            current.add_edge(int(parts[1]), int(parts[2]), str(parts[3]))
    if current is not None:
        graphs.append(current)
    return graphs


def load_spmf_graphs(path: str | Path) -> GraphDB:
    return parse_spmf_graphs(Path(path).read_text(encoding="utf-8"))


def graph_to_spmf_text(graph: Graph) -> str:
    lines = [f"t # {graph.gid}"]
    for vid, lbl in sorted(graph.vertices.items()):
        lines.append(f"v {vid} {lbl}")
    for u, v, lbl in sorted(graph.edges(), key=lambda e: (e[0], e[1])):
        lines.append(f"e {u} {v} {lbl}")
    return "\n".join(lines)


def write_spmf_graphs(path: str | Path, graphs: Sequence[Graph]) -> None:
    Path(path).write_text(
        "\n\n".join(graph_to_spmf_text(g) for g in graphs) + "\n",
        encoding="utf-8",
    )
