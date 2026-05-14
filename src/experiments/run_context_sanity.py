"""Sanity check: run gSpan, cgSpan, TKG on the contextTKG toy dataset.

Expected results (3 graphs, minsup = ceil(0.9 * 3) = 3):
  - gSpan:  finds all frequent subgraphs (vertices + edges appearing in all 3 graphs)
  - cgSpan: finds only the closed ones among those
  - TKG k=3: finds the top-3 by support (tie-safe)

This script replaces the old exact_kernels-based sanity check. It now tests the
actual paper-faithful implementations.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cgspan.cgspan import ClosedPattern, cgspan
from src.common.spmf_io import load_spmf_graphs, write_spmf_graphs
from src.dfs.dfs_edge import DFSEdge
from src.gspan.gspan import FreqPattern, gspan
from src.tkg.tkg import TopKPattern, tkg

CONTEXT_TEXT = """t # 0
v 0 10
v 1 11
v 2 10
v 3 11
e 0 1 20
e 1 2 23
e 1 3 22

t # 1
v 4 10
v 5 11
e 4 5 20

t # 2
v 6 10
v 7 10
v 8 11
v 9 11
e 6 7 21
e 7 8 23
e 7 9 20
e 8 9 22
"""


def _dfs_code_to_spmf_block(
    dfs_code: List[DFSEdge],
    support: int,
    graph_ids: List[int],
    idx: int,
    vertex_label: str | None = None,
) -> str:
    """Convert a DFS-code pattern to an SPMF-compatible text block."""
    lines = [f"t # {idx} * {support}"]
    if vertex_label is not None:
        # Single-vertex pattern
        lines.append(f"v 0 {vertex_label}")
    else:
        vmap: dict[int, str] = {}
        for edge in dfs_code:
            vmap[edge.frm] = edge.frm_label
            vmap[edge.to] = edge.to_label
        for vid in sorted(vmap):
            lines.append(f"v {vid} {vmap[vid]}")
        for edge in dfs_code:
            lines.append(f"e {edge.frm} {edge.to} {edge.edge_label}")
    lines.append("x " + " ".join(str(g) for g in sorted(graph_ids)))
    return "\n".join(lines)


def _write_freq_patterns(path: Path, patterns: List[FreqPattern]) -> None:
    blocks = [
        _dfs_code_to_spmf_block(p.dfs_code, p.support, p.graph_ids, i, p.vertex_label)
        for i, p in enumerate(patterns)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _write_closed_patterns(path: Path, patterns: List[ClosedPattern]) -> None:
    blocks = [
        _dfs_code_to_spmf_block(p.dfs_code, p.support, p.graph_ids, i)
        for i, p in enumerate(patterns)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _write_topk_patterns(path: Path, patterns: List[TopKPattern]) -> None:
    blocks = [
        _dfs_code_to_spmf_block(p.dfs_code, p.support, p.graph_ids, i, p.vertex_label)
        for i, p in enumerate(patterns)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _pattern_summary(patterns, label: str) -> dict:
    return {
        "algorithm": label,
        "count": len(patterns),
        "patterns": [
            {
                "idx": i,
                "support": p.support,
                "graph_ids": sorted(p.graph_ids),
                "edges": len(p.dfs_code),
                "vertex_label": getattr(p, "vertex_label", None),
            }
            for i, p in enumerate(patterns)
        ],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_ref = root / "data" / "reference"
    sanity_dir = root / "results" / "sanity"
    data_ref.mkdir(parents=True, exist_ok=True)
    sanity_dir.mkdir(parents=True, exist_ok=True)

    # Write contextTKG dataset and load as src.common.graph.Graph objects
    input_path = data_ref / "contextTKG_reconstructed.txt"
    input_path.write_text(CONTEXT_TEXT, encoding="utf-8")
    graphs = load_spmf_graphs(input_path)

    minsup = max(1, math.ceil(0.9 * len(graphs)))  # ceil(0.9 * 3) = 3
    k = 3
    max_edges = 3

    print(f"Dataset: {len(graphs)} graphs | minsup={minsup} | k={k} | max_edges={max_edges}")

    # Run all three algorithms
    gspan_patterns = gspan(graphs, minsup=minsup, max_edges=max_edges)
    print(f"gSpan:  {len(gspan_patterns)} frequent patterns")

    cgspan_patterns = cgspan(graphs, minsup=minsup, max_edges=max_edges)
    print(f"cgSpan: {len(cgspan_patterns)} closed patterns")

    tkg_patterns = tkg(graphs, k=k, max_edges=max_edges)
    print(f"TKG k={k}: {len(tkg_patterns)} top-k patterns")

    # Sanity assertions
    assert len(gspan_patterns) >= 1, "gSpan must find at least 1 pattern"
    assert len(cgspan_patterns) >= 1, "cgSpan must find at least 1 closed pattern"
    assert len(tkg_patterns) >= 1, "TKG must find at least 1 pattern"
    assert len(cgspan_patterns) <= len(gspan_patterns), (
        "Closed pattern count must be ≤ frequent pattern count"
    )

    # Write output files
    _write_freq_patterns(sanity_dir / "gspan_minsup_output.txt", gspan_patterns)
    _write_closed_patterns(sanity_dir / "cgspan_minsup_output.txt", cgspan_patterns)
    _write_topk_patterns(sanity_dir / "tkg_k3_output.txt", tkg_patterns)

    summary = {
        "dataset": str(input_path),
        "graphs": len(graphs),
        "minsup": minsup,
        "k": k,
        "max_edges": max_edges,
        "results": {
            "gspan_frequent": len(gspan_patterns),
            "cgspan_closed": len(cgspan_patterns),
            "tkg_topk": len(tkg_patterns),
        },
        "gspan": _pattern_summary(gspan_patterns, "gSpan"),
        "cgspan": _pattern_summary(cgspan_patterns, "cgSpan"),
        "tkg": _pattern_summary(tkg_patterns, "TKG"),
    }
    summary_path = sanity_dir / "context_sanity_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary written to: {summary_path}")
    print("All assertions passed.")
