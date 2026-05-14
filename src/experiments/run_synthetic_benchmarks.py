"""Synthetic benchmarks: compare gSpan, cgSpan, and TKG on generated graph databases.

Replaces the old exact_kernels-based benchmark. Now tests the actual paper-faithful
implementations and measures their runtime separately.

Constants are tuned conservatively (MAX_EDGES=3, MINSUP_RATIO=0.10) so that gSpan
(exhaustive search) finishes in a reasonable time on the 50–300 graph datasets.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cgspan.cgspan import cgspan
from src.common.graph import Graph
from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import gspan
from src.synthetic.generate_graph_datasets import DatasetSpec, generate_all
from src.tkg.tkg import tkg

MAX_EDGES = 3       # keep low so gSpan is tractable on 300-graph datasets
K = 10              # top-k for TKG
MINSUP_RATIO = 0.10 # 10% of graph count
MINSUP_MIN_ABS = 3  # never below 3 graphs absolute


@dataclass
class BenchmarkRow:
    dataset_name: str
    graphs: int
    vertices_per_graph: int
    edges_per_graph: int
    max_edges: int
    minsup_absolute: int
    k: int
    gspan_patterns: int
    cgspan_patterns: int
    tkg_patterns: int
    gspan_sec: float
    cgspan_sec: float
    tkg_sec: float
    total_sec: float


def _benchmark_dataset(name: str, graphs: List[Graph], spec: DatasetSpec) -> BenchmarkRow:
    minsup = max(MINSUP_MIN_ABS, math.ceil(MINSUP_RATIO * len(graphs)))

    t0 = time.perf_counter()

    gspan_pats = gspan(graphs, minsup=minsup, max_edges=MAX_EDGES)
    t1 = time.perf_counter()

    cgspan_pats = cgspan(graphs, minsup=minsup, max_edges=MAX_EDGES)
    t2 = time.perf_counter()

    tkg_pats = tkg(graphs, k=K, max_edges=MAX_EDGES)
    t3 = time.perf_counter()

    return BenchmarkRow(
        dataset_name=name,
        graphs=len(graphs),
        vertices_per_graph=spec.vertices_per_graph,
        edges_per_graph=spec.edges_per_graph,
        max_edges=MAX_EDGES,
        minsup_absolute=minsup,
        k=K,
        gspan_patterns=len(gspan_pats),
        cgspan_patterns=len(cgspan_pats),
        tkg_patterns=len(tkg_pats),
        gspan_sec=round(t1 - t0, 4),
        cgspan_sec=round(t2 - t1, 4),
        tkg_sec=round(t3 - t2, 4),
        total_sec=round(t3 - t0, 4),
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "generated"
    bench_dir = root / "results" / "benchmarks"
    fig_dir = root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Generate synthetic SPMF files with fixed seeds
    specs_list = generate_all(data_dir)
    spec_by_name = {s.name: s for s in specs_list}

    rows = []
    for txt_file in sorted(data_dir.glob("synth_*.txt")):
        name = txt_file.stem
        spec = spec_by_name[name]
        graphs = load_spmf_graphs(txt_file)  # → List[src.common.graph.Graph]
        print(f"Benchmarking {name} ({len(graphs)} graphs)…", end=" ", flush=True)
        row = _benchmark_dataset(name, graphs, spec)
        print(
            f"gSpan={row.gspan_patterns}p/{row.gspan_sec:.2f}s "
            f"cgSpan={row.cgspan_patterns}p/{row.cgspan_sec:.2f}s "
            f"TKG={row.tkg_patterns}p/{row.tkg_sec:.2f}s"
        )
        rows.append(asdict(row))

    df = pd.DataFrame(rows).sort_values("graphs")
    csv_path = bench_dir / "synthetic_benchmark_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nCSV saved: {csv_path}")

    # --- Plot 1: Runtime comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.3))

    ax = axes[0]
    ax.plot(df["graphs"], df["gspan_sec"],  marker="o", label="gSpan")
    ax.plot(df["graphs"], df["cgspan_sec"], marker="o", label="cgSpan")
    ax.plot(df["graphs"], df["tkg_sec"],    marker="o", label="TKG")
    ax.set_xlabel("Số lượng đồ thị")
    ax.set_ylabel("Thời gian (giây)")
    ax.set_title("Runtime theo số đồ thị")
    ax.legend()

    ax = axes[1]
    ax.plot(df["graphs"], df["gspan_patterns"],  marker="o", label="gSpan (frequent)")
    ax.plot(df["graphs"], df["cgspan_patterns"], marker="o", label="cgSpan (closed)")
    ax.plot(df["graphs"], df["tkg_patterns"],    marker="o", label=f"TKG top-{K}")
    ax.set_xlabel("Số lượng đồ thị")
    ax.set_ylabel("Số lượng pattern")
    ax.set_title("Cardinality pattern theo số đồ thị")
    ax.legend()

    fig.tight_layout()
    runtime_fig = fig_dir / "synthetic_scaling_runtime.png"
    fig.savefig(runtime_fig, dpi=220)
    plt.close(fig)
    print(f"Chart saved: {runtime_fig}")

    # --- Plot 2: Algorithm comparison bar chart (largest dataset) ---
    last = df.iloc[-1]
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.3))
    algos = ["gSpan", "cgSpan", f"TKG k={K}"]
    times = [last["gspan_sec"], last["cgspan_sec"], last["tkg_sec"]]
    counts = [last["gspan_patterns"], last["cgspan_patterns"], last["tkg_patterns"]]
    x = range(len(algos))
    bars = ax2.bar(x, times, color=["steelblue", "darkorange", "green"])
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(
        [f"{a}\n({int(c)} patterns)" for a, c in zip(algos, counts)]
    )
    ax2.set_ylabel("Thời gian (giây)")
    ax2.set_title(f"Runtime trên {int(last['graphs'])} đồ thị (max_edges={MAX_EDGES})")
    fig2.tight_layout()
    bar_fig = fig_dir / "synthetic_algorithm_comparison.png"
    fig2.savefig(bar_fig, dpi=220)
    plt.close(fig2)
    print(f"Chart saved: {bar_fig}")
