from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict, Dict, Iterable, List, Sequence, Set, Tuple

import networkx as nx

Signature = Tuple[int, Tuple[str, ...], Tuple[Tuple[int, int, str], ...]]
SupportMap = Dict[Signature, Set[int]]

node_match = nx.algorithms.isomorphism.categorical_node_match("label", None)
edge_match = nx.algorithms.isomorphism.categorical_edge_match("label", None)


@dataclass
class BenchmarkSummary:
    dataset_name: str
    graphs: int
    vertices_per_graph: int
    edges_per_graph: int
    max_edges_enumerated: int
    minsup_absolute: int
    k: int
    unique_patterns: int
    frequent_patterns: int
    closed_patterns: int
    topk_patterns_with_ties: int
    support_enumeration_sec: float
    frequent_filter_sec: float
    closed_filter_sec: float
    topk_select_sec: float
    total_sec: float


def canonical_signature(graph: nx.Graph) -> Signature:
    nodes = list(graph.nodes())
    n = len(nodes)
    node_labels = {u: str(graph.nodes[u]["label"]) for u in nodes}
    edges = [(u, v, str(data["label"])) for u, v, data in graph.edges(data=True)]
    best: Signature | None = None
    for perm in itertools.permutations(nodes):
        mapping = {old: i for i, old in enumerate(perm)}
        label_seq = tuple(node_labels[perm[i]] for i in range(n))
        rel_edges = []
        for u, v, elabel in edges:
            a, b = mapping[u], mapping[v]
            if a > b:
                a, b = b, a
            rel_edges.append((a, b, elabel))
        rel_edges.sort()
        sig: Signature = (n, label_seq, tuple(rel_edges))
        if best is None or sig < best:
            best = sig
    if best is None:
        raise ValueError("Empty graph does not have a signature in this benchmark")
    return best


def graph_from_signature(signature: Signature) -> nx.Graph:
    n, labels, edges = signature
    graph = nx.Graph()
    for node_id, label in enumerate(labels):
        graph.add_node(node_id, label=label)
    for u, v, label in edges:
        graph.add_edge(u, v, label=label)
    return graph


def connected_edge_subgraphs(graph: nx.Graph, max_edges: int = 4) -> Set[Signature]:
    signatures: Set[Signature] = set()

    for node in graph.nodes():
        single = nx.Graph()
        single.add_node(0, label=graph.nodes[node]["label"])
        signatures.add(canonical_signature(single))

    edge_list = list(graph.edges())
    m = len(edge_list)
    for r in range(1, min(max_edges, m) + 1):
        for subset in itertools.combinations(edge_list, r):
            nodes = set()
            for u, v in subset:
                nodes.add(u)
                nodes.add(v)
            candidate = nx.Graph()
            for u in nodes:
                candidate.add_node(u, label=graph.nodes[u]["label"])
            for u, v in subset:
                candidate.add_edge(u, v, label=graph.edges[u, v]["label"])
            if nx.is_connected(candidate):
                signatures.add(canonical_signature(candidate))
    return signatures


def support_map(graphs: Sequence[tuple[int, nx.Graph]], max_edges: int = 4) -> SupportMap:
    support_sets: DefaultDict[Signature, Set[int]] = defaultdict(set)
    for gid, graph in graphs:
        for signature in connected_edge_subgraphs(graph, max_edges=max_edges):
            support_sets[signature].add(gid)
    return dict(support_sets)


def is_subgraph(sub_sig: Signature, super_sig: Signature) -> bool:
    smaller = graph_from_signature(sub_sig)
    bigger = graph_from_signature(super_sig)
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        bigger,
        smaller,
        node_match=node_match,
        edge_match=edge_match,
    )
    return matcher.subgraph_is_isomorphic()


def closed_patterns(freq_sigs: Sequence[Signature], support_sets: SupportMap) -> List[Signature]:
    freq_list = list(freq_sigs)
    graph_cache = {sig: graph_from_signature(sig) for sig in freq_list}
    results: list[Signature] = []
    iso_cache: dict[tuple[Signature, Signature], bool] = {}

    for pattern in freq_list:
        support = len(support_sets[pattern])
        g_pat = graph_cache[pattern]
        closed_flag = True
        for candidate in freq_list:
            if pattern == candidate:
                continue
            if len(support_sets[candidate]) != support:
                continue
            g_cand = graph_cache[candidate]
            if g_cand.number_of_edges() < g_pat.number_of_edges():
                continue
            if g_cand.number_of_edges() == g_pat.number_of_edges() and g_cand.number_of_nodes() <= g_pat.number_of_nodes():
                continue
            key = (pattern, candidate)
            if key not in iso_cache:
                matcher = nx.algorithms.isomorphism.GraphMatcher(
                    g_cand,
                    g_pat,
                    node_match=node_match,
                    edge_match=edge_match,
                )
                iso_cache[key] = matcher.subgraph_is_isomorphic()
            if iso_cache[key]:
                closed_flag = False
                break
        if closed_flag:
            results.append(pattern)

    results.sort(key=lambda sig: (-len(support_sets[sig]), sig))
    return results


def top_k_patterns(patterns: Sequence[Signature], support_sets: SupportMap, k: int) -> List[Signature]:
    ranked = sorted(patterns, key=lambda sig: (-len(support_sets[sig]), sig))
    if len(ranked) <= k:
        return ranked
    kth_support = len(support_sets[ranked[k - 1]])
    return [sig for sig in ranked if len(support_sets[sig]) >= kth_support]


def signature_to_text(signature: Signature, support_ids: Iterable[int] | None = None, idx: int = 0) -> str:
    graph = graph_from_signature(signature)
    lines = [f"t # {idx}" + (f" * {len(list(support_ids))}" if support_ids is not None else "")]
    for node, data in graph.nodes(data=True):
        lines.append(f"v {node} {data['label']}")
    for u, v, data in graph.edges(data=True):
        lines.append(f"e {u} {v} {data['label']}")
    if support_ids is not None:
        ids = list(sorted(support_ids))
        lines.append("x " + " ".join(str(x) for x in ids))
    return "\n".join(lines)


def write_patterns(path: str, patterns: Sequence[Signature], support_sets: SupportMap) -> None:
    from pathlib import Path

    blocks = []
    for idx, sig in enumerate(patterns):
        blocks.append(signature_to_text(sig, support_sets[sig], idx=idx))
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
