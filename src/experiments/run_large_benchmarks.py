"""Large-scale benchmark: compare gSpan, cgSpan, TKG across two dimensions.

Dimension 1 — Scale: fix minsup=15%, vary graph count (100 → 1000), max_edges=5
  Shows how each algorithm scales with database size.

Dimension 2 — Minsup sensitivity: fix 500 graphs, vary minsup (5% → 30%), max_edges=5
  Shows how lower support threshold affects pattern count and runtime.
  (Low minsup → many patterns → cgSpan pruning advantage is most visible)

Uses max_edges=5 (deeper than default 3) to stress the search space.

Run:
    python src/experiments/run_large_benchmarks.py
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
from src.synthetic.generate_graph_datasets import DatasetSpec, generate_dataset
from src.common.spmf_graph_io import write_spmf_graphs as _write_nx_graphs
from src.tkg.tkg import tkg

MAX_EDGES = 5       # deeper search space to stress algorithms
K = 10

# --- Dimension 1: scale test ---
SCALE_MINSUP_RATIO = 0.15
SCALE_GRAPH_COUNTS = [100, 300, 500, 1000]

# --- Dimension 2: minsup sensitivity (fixed 500 graphs) ---
MINSUP_FIXED_GRAPHS = 500
MINSUP_RATIOS = [0.05, 0.10, 0.15, 0.20, 0.30]

SEED = 42
VERTICES = 10
EDGES = 12


@dataclass
class BenchmarkRow:
    exp_type: str           # "scale" or "minsup"
    graphs: int
    minsup_ratio: float
    minsup_absolute: int
    max_edges: int
    k: int
    gspan_patterns: int
    cgspan_patterns: int
    tkg_patterns: int
    gspan_sec: float
    cgspan_sec: float
    tkg_sec: float
    total_sec: float


def _run_one(
    graphs: List[Graph],
    minsup_abs: int,
    exp_type: str,
    minsup_ratio: float,
) -> BenchmarkRow:
    t0 = time.perf_counter()

    gspan_pats = gspan(graphs, minsup=minsup_abs, max_edges=MAX_EDGES)
    t1 = time.perf_counter()

    cgspan_pats = cgspan(graphs, minsup=minsup_abs, max_edges=MAX_EDGES)
    t2 = time.perf_counter()

    tkg_pats = tkg(graphs, k=K, max_edges=MAX_EDGES)
    t3 = time.perf_counter()

    return BenchmarkRow(
        exp_type=exp_type,
        graphs=len(graphs),
        minsup_ratio=minsup_ratio,
        minsup_absolute=minsup_abs,
        max_edges=MAX_EDGES,
        k=K,
        gspan_patterns=len(gspan_pats),
        cgspan_patterns=len(cgspan_pats),
        tkg_patterns=len(tkg_pats),
        gspan_sec=round(t1 - t0, 4),
        cgspan_sec=round(t2 - t1, 4),
        tkg_sec=round(t3 - t2, 4),
        total_sec=round(t3 - t0, 4),
    )


def _load_or_generate(data_dir: Path, n: int) -> List[Graph]:
    """Return List[Graph] for n synthetic graphs (generate + cache as SPMF file)."""
    txt = data_dir / f"large_g{n:05d}_v{VERTICES}_e{EDGES}_seed{SEED}.txt"
    if not txt.exists():
        spec = DatasetSpec(
            name=txt.stem,
            graph_count=n,
            vertices_per_graph=VERTICES,
            edges_per_graph=EDGES,
            seed=SEED,
        )
        nx_graphs = generate_dataset(spec)
        _write_nx_graphs(txt, nx_graphs)
        print(f"  Generated {txt.name}")
    return load_spmf_graphs(txt)


def _plot_scale(df_scale: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5))

    ax = axes[0]
    ax.plot(df_scale["graphs"], df_scale["gspan_sec"],  marker="o", linewidth=2, label="gSpan")
    ax.plot(df_scale["graphs"], df_scale["cgspan_sec"], marker="s", linewidth=2, label="cgSpan")
    ax.plot(df_scale["graphs"], df_scale["tkg_sec"],    marker="^", linewidth=2, label="TKG")
    ax.set_xlabel("Số lượng đồ thị (database size)")
    ax.set_ylabel("Thời gian (giây)")
    ax.set_title(f"Runtime vs Database Size\n(max_edges={MAX_EDGES}, minsup={int(SCALE_MINSUP_RATIO*100)}%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(df_scale["graphs"], df_scale["gspan_patterns"],  marker="o", linewidth=2, label="gSpan (frequent)")
    ax.plot(df_scale["graphs"], df_scale["cgspan_patterns"], marker="s", linewidth=2, label="cgSpan (closed)")
    ax.plot(df_scale["graphs"], df_scale["tkg_patterns"],    marker="^", linewidth=2, label=f"TKG top-{K}")
    ax.set_xlabel("Số lượng đồ thị")
    ax.set_ylabel("Số lượng pattern tìm được")
    ax.set_title(f"Pattern Count vs Database Size\n(max_edges={MAX_EDGES}, minsup={int(SCALE_MINSUP_RATIO*100)}%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "large_scale_comparison.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Chart saved: {out}")


def _plot_minsup(df_minsup: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5))

    x = df_minsup["minsup_ratio"] * 100  # display as %

    ax = axes[0]
    ax.plot(x, df_minsup["gspan_sec"],  marker="o", linewidth=2, label="gSpan")
    ax.plot(x, df_minsup["cgspan_sec"], marker="s", linewidth=2, label="cgSpan")
    ax.plot(x, df_minsup["tkg_sec"],    marker="^", linewidth=2, label="TKG")
    ax.set_xlabel("Ngưỡng minsup (%)")
    ax.set_ylabel("Thời gian (giây)")
    ax.set_title(f"Runtime vs Minsup Threshold\n({MINSUP_FIXED_GRAPHS} graphs, max_edges={MAX_EDGES})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()  # low minsup (harder) on the left

    ax = axes[1]
    ax.plot(x, df_minsup["gspan_patterns"],  marker="o", linewidth=2, label="gSpan (frequent)")
    ax.plot(x, df_minsup["cgspan_patterns"], marker="s", linewidth=2, label="cgSpan (closed)")
    ax.plot(x, df_minsup["tkg_patterns"],    marker="^", linewidth=2, label=f"TKG top-{K}")
    ax.set_xlabel("Ngưỡng minsup (%)")
    ax.set_ylabel("Số lượng pattern tìm được")
    ax.set_title(f"Pattern Count vs Minsup\n({MINSUP_FIXED_GRAPHS} graphs, max_edges={MAX_EDGES})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

    fig.tight_layout()
    out = fig_dir / "large_minsup_sensitivity.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Chart saved: {out}")


def _plot_ratio(df_scale: pd.DataFrame, fig_dir: Path) -> None:
    """Show cgSpan/gSpan pattern ratio and speedup to highlight pruning efficiency."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5))

    ratio = df_scale["cgspan_patterns"] / df_scale["gspan_patterns"].replace(0, 1)
    speedup = df_scale["gspan_sec"] / df_scale["cgspan_sec"].replace(0, 1e-6)

    ax = axes[0]
    ax.bar(df_scale["graphs"].astype(str), ratio, color="darkorange", alpha=0.8)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Số lượng đồ thị")
    ax.set_ylabel("Tỉ lệ closed/frequent patterns")
    ax.set_title("Tỉ lệ cgSpan / gSpan patterns\n(< 1.0 → cgSpan loại nhiều non-closed patterns)")
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    ax.plot(df_scale["graphs"], df_scale["gspan_sec"],  marker="o", linewidth=2, label="gSpan")
    ax.plot(df_scale["graphs"], df_scale["cgspan_sec"], marker="s", linewidth=2, label="cgSpan")
    ax.plot(df_scale["graphs"], df_scale["tkg_sec"],    marker="^", linewidth=2, label="TKG")
    ax.fill_between(
        df_scale["graphs"],
        df_scale["cgspan_sec"],
        df_scale["gspan_sec"],
        alpha=0.12,
        color="steelblue",
        label="cgSpan advantage",
    )
    ax.set_xlabel("Số lượng đồ thị")
    ax.set_ylabel("Thời gian (giây)")
    ax.set_title("Runtime — Vùng xanh = lợi thế cgSpan so với gSpan")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = fig_dir / "large_pruning_efficiency.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Chart saved: {out}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "generated"
    bench_dir = root / "results" / "benchmarks"
    fig_dir = root / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: List[BenchmarkRow] = []

    # ── Dimension 1: scale test ────────────────────────────────────────────────
    print("=== Dimension 1: Scale test (minsup=15%, max_edges=5) ===")
    for n in SCALE_GRAPH_COUNTS:
        graphs = _load_or_generate(data_dir, n)
        minsup_abs = max(3, math.ceil(SCALE_MINSUP_RATIO * n))
        print(f"  n={n:5d} | minsup={minsup_abs:4d} ({SCALE_MINSUP_RATIO*100:.0f}%)…", end=" ", flush=True)
        row = _run_one(graphs, minsup_abs, "scale", SCALE_MINSUP_RATIO)
        print(
            f"gSpan={row.gspan_patterns}p/{row.gspan_sec:.3f}s  "
            f"cgSpan={row.cgspan_patterns}p/{row.cgspan_sec:.3f}s  "
            f"TKG={row.tkg_patterns}p/{row.tkg_sec:.3f}s"
        )
        rows.append(row)

    # ── Dimension 2: minsup sensitivity ──────────────────────────────────────
    print(f"\n=== Dimension 2: Minsup sensitivity ({MINSUP_FIXED_GRAPHS} graphs, max_edges=5) ===")
    graphs_fixed = _load_or_generate(data_dir, MINSUP_FIXED_GRAPHS)
    for ratio in MINSUP_RATIOS:
        minsup_abs = max(3, math.ceil(ratio * MINSUP_FIXED_GRAPHS))
        print(f"  minsup={ratio*100:.0f}% ({minsup_abs:3d} graphs)…", end=" ", flush=True)
        row = _run_one(graphs_fixed, minsup_abs, "minsup", ratio)
        print(
            f"gSpan={row.gspan_patterns}p/{row.gspan_sec:.3f}s  "
            f"cgSpan={row.cgspan_patterns}p/{row.cgspan_sec:.3f}s  "
            f"TKG={row.tkg_patterns}p/{row.tkg_sec:.3f}s"
        )
        rows.append(row)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    df_all = pd.DataFrame([asdict(r) for r in rows])
    csv_path = bench_dir / "large_benchmark_summary.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"\nCSV saved: {csv_path}")

    df_scale  = df_all[df_all["exp_type"] == "scale"].copy()
    df_minsup = df_all[df_all["exp_type"] == "minsup"].sort_values("minsup_ratio")

    # ── Charts ────────────────────────────────────────────────────────────────
    _plot_scale(df_scale, fig_dir)
    _plot_minsup(df_minsup, fig_dir)
    _plot_ratio(df_scale, fig_dir)

    print("\nDone.")
