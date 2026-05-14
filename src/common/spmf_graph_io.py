from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import networkx as nx

GraphRecord = Tuple[int, nx.Graph]


def parse_spmf_graphs(text: str) -> List[GraphRecord]:
    graphs: List[GraphRecord] = []
    current: nx.Graph | None = None
    gid: int | None = None
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "t":
            if current is not None and gid is not None:
                graphs.append((gid, current))
            gid = int(parts[2])
            current = nx.Graph()
            current.graph["gid"] = gid
        elif tag == "v":
            if current is None:
                raise ValueError("Encountered vertex before graph header")
            node = int(parts[1])
            label = str(parts[2])
            current.add_node(node, label=label)
        elif tag == "e":
            if current is None:
                raise ValueError("Encountered edge before graph header")
            u = int(parts[1])
            v = int(parts[2])
            label = str(parts[3])
            current.add_edge(u, v, label=label)
        else:
            raise ValueError(f"Unsupported line in SPMF graph file: {line}")
    if current is not None and gid is not None:
        graphs.append((gid, current))
    return graphs


def load_spmf_graph_file(path: str | Path) -> List[GraphRecord]:
    return parse_spmf_graphs(Path(path).read_text(encoding="utf-8"))


def graph_to_spmf_lines(gid: int, graph: nx.Graph) -> list[str]:
    lines = [f"t # {gid}"]
    for node, data in sorted(graph.nodes(data=True)):
        lines.append(f"v {node} {data['label']}")
    for u, v, data in sorted(graph.edges(data=True)):
        lines.append(f"e {u} {v} {data['label']}")
    return lines


def write_spmf_graphs(path: str | Path, graphs: Sequence[GraphRecord]) -> None:
    blocks = []
    for gid, graph in graphs:
        blocks.append("\n".join(graph_to_spmf_lines(gid, graph)))
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
