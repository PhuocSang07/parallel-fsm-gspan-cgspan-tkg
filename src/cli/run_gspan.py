"""CLI: run gSpan on an SPMF graph file.

Usage:
  python -m src.cli.run_gspan <input.txt> <minsup_ratio> [--max-edges N]

minsup_ratio: float in (0, 1], e.g. 0.9 means 90% of graphs.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import gspan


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
    parser = argparse.ArgumentParser(description="gSpan frequent subgraph mining")
    parser.add_argument("input", help="SPMF graph database file")
    parser.add_argument("minsup", type=float, help="minimum support ratio (0,1]")
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    graphs = load_spmf_graphs(args.input)
    minsup_abs = max(1, math.ceil(args.minsup * len(graphs)))
    print(f"Graphs: {len(graphs)}, minsup ratio={args.minsup}, abs={minsup_abs}")

    patterns = gspan(graphs, minsup=minsup_abs, max_edges=args.max_edges)
    print(f"Frequent patterns found: {len(patterns)}")

    out = args.output or args.input.replace(".txt", "_gspan_out.txt")
    blocks = [_pattern_to_text(p, i) for i, p in enumerate(patterns)]
    Path(out).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Output written to: {out}")


if __name__ == "__main__":
    main()
