"""CLI: run TKG on an SPMF graph file.

Usage:
  python -m src.cli.run_tkg <input.txt> <k> [--max-edges N]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from src.common.spmf_io import load_spmf_graphs
from src.tkg.tkg import tkg


def _pattern_to_text(pat, idx: int) -> str:
    lines = [f"t # {idx} * {pat.support}"]
    from src.dfs.canonical_test import dfs_code_to_graph
    g = dfs_code_to_graph(pat.dfs_code)
    for vid, lbl in sorted(g.vertices.items()):
        lines.append(f"v {vid} {lbl}")
    for u, v, lbl in sorted(g.edges(), key=lambda e: (e[0], e[1])):
        lines.append(f"e {u} {v} {lbl}")
    lines.append("x " + " ".join(str(gid) for gid in pat.graph_ids))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="TKG top-k frequent subgraph mining")
    parser.add_argument("input", help="SPMF graph database file")
    parser.add_argument("k", type=int, help="number of top patterns")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    graphs = load_spmf_graphs(args.input)
    print(f"Graphs: {len(graphs)}, k={args.k}")

    patterns = tkg(graphs, k=args.k, max_edges=args.max_edges)
    print(f"Top-k patterns (with ties): {len(patterns)}")

    out = args.output or args.input.replace(".txt", "_tkg_out.txt")
    blocks = [_pattern_to_text(p, i) for i, p in enumerate(patterns)]
    Path(out).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Output written to: {out}")


if __name__ == "__main__":
    main()
