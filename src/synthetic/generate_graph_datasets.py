from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import networkx as nx

from src.common.spmf_graph_io import write_spmf_graphs


@dataclass
class DatasetSpec:
    name: str
    graph_count: int
    vertices_per_graph: int
    edges_per_graph: int
    seed: int
    path_motif_probability: float = 0.70
    triangle_motif_probability: float = 0.50
    fork_motif_probability: float = 0.40


def _embed_path_motif(graph: nx.Graph, rng: random.Random) -> None:
    a, b, c = rng.sample(list(graph.nodes()), 3)
    graph.nodes[a]["label"] = "10"
    graph.nodes[b]["label"] = "11"
    graph.nodes[c]["label"] = "10"
    graph.add_edge(a, b, label="20")
    graph.add_edge(b, c, label="23")


def _embed_triangle_motif(graph: nx.Graph, rng: random.Random) -> None:
    a, b, c = rng.sample(list(graph.nodes()), 3)
    graph.nodes[a]["label"] = "10"
    graph.nodes[b]["label"] = "11"
    graph.nodes[c]["label"] = "11"
    graph.add_edge(a, b, label="20")
    graph.add_edge(b, c, label="22")
    graph.add_edge(a, c, label="24")


def _embed_fork_motif(graph: nx.Graph, rng: random.Random) -> None:
    center, n1, n2, n3 = rng.sample(list(graph.nodes()), 4)
    graph.nodes[center]["label"] = "11"
    graph.nodes[n1]["label"] = "10"
    graph.nodes[n2]["label"] = "12"
    graph.nodes[n3]["label"] = "10"
    graph.add_edge(center, n1, label="20")
    graph.add_edge(center, n2, label="21")
    graph.add_edge(center, n3, label="22")


def generate_single_graph(gid: int, spec: DatasetSpec) -> nx.Graph:
    rng = random.Random(spec.seed + gid)
    graph = nx.Graph(gid=gid)
    node_labels = ["10", "11", "12", "13", "14"]
    edge_labels = ["20", "21", "22", "23", "24", "25"]

    for node in range(spec.vertices_per_graph):
        graph.add_node(node, label=rng.choice(node_labels))

    # connected random backbone
    for node in range(1, spec.vertices_per_graph):
        parent = rng.randrange(node)
        graph.add_edge(node, parent, label=rng.choice(edge_labels))

    if rng.random() < spec.path_motif_probability and spec.vertices_per_graph >= 3:
        _embed_path_motif(graph, rng)
    if rng.random() < spec.triangle_motif_probability and spec.vertices_per_graph >= 3:
        _embed_triangle_motif(graph, rng)
    if rng.random() < spec.fork_motif_probability and spec.vertices_per_graph >= 4:
        _embed_fork_motif(graph, rng)

    while graph.number_of_edges() < spec.edges_per_graph:
        u, v = rng.sample(list(graph.nodes()), 2)
        graph.add_edge(u, v, label=rng.choice(edge_labels))

    graph.graph["gid"] = gid
    return graph


def generate_dataset(spec: DatasetSpec):
    return [(gid, generate_single_graph(gid, spec)) for gid in range(spec.graph_count)]


def generate_all(output_dir: str | Path) -> list[DatasetSpec]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    specs = [
        DatasetSpec(name="synth_g050_v10_e12_seed42", graph_count=50, vertices_per_graph=10, edges_per_graph=12, seed=42),
        DatasetSpec(name="synth_g100_v10_e12_seed42", graph_count=100, vertices_per_graph=10, edges_per_graph=12, seed=42),
        DatasetSpec(name="synth_g200_v10_e12_seed42", graph_count=200, vertices_per_graph=10, edges_per_graph=12, seed=42),
        DatasetSpec(name="synth_g300_v10_e12_seed42", graph_count=300, vertices_per_graph=10, edges_per_graph=12, seed=42),
    ]

    manifest = []
    for spec in specs:
        graphs = generate_dataset(spec)
        file_path = output_path / f"{spec.name}.txt"
        write_spmf_graphs(file_path, graphs)
        manifest.append({**asdict(spec), "file": file_path.name})

    (output_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return specs


if __name__ == "__main__":
    package_root = Path(__file__).resolve().parents[2]
    generate_all(package_root / "data" / "generated")
