"""1-million-graph benchmark for gSpan, cgSpan, TKG.

Stages:
  1. Generate 1M synthetic graphs → SPMF file (fast writer, no NetworkX)
  2. Load into List[Graph]
  3. Run gSpan / cgSpan / TKG (minsup=15%, max_edges=5, k=10)
  4. Report runtime + peak memory per stage

Run:
    python src/experiments/run_1m_benchmark.py

"""

from __future__ import annotations

import math
import os
import random
import sys
import time
import tracemalloc
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cgspan.cgspan import cgspan
from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import gspan
from src.tkg.tkg import tkg

# ── Config ────────────────────────────────────────────────────────────────────
N_GRAPHS     = 1_000_000
VERTICES     = 10
EDGES_TARGET = 12
SEED         = 42
MAX_EDGES    = 5
MINSUP_RATIO = 0.15
K            = 10

VERTEX_LABELS = ["10", "11", "12", "13", "14"]
EDGE_LABELS   = ["20", "21", "22", "23", "24", "25"]

# Also run at smaller milestones to show scaling curve
MILESTONES = [100_000, 500_000, 1_000_000]


def _fmt_time(s: float) -> str:
    if s < 60:
        return f"{s:.2f}s"
    return f"{s/60:.1f}min"


def _fmt_mem(b: int) -> str:
    if b < 1024**2:
        return f"{b/1024:.0f}KB"
    if b < 1024**3:
        return f"{b/1024**2:.1f}MB"
    return f"{b/1024**3:.2f}GB"


# ── Fast SPMF generator (no NetworkX) ────────────────────────────────────────
def _generate_spmf_fast(path: Path, n: int, seed: int = SEED) -> None:
    """Write n synthetic graphs to path in SPMF format.

    Bypasses NetworkX — ~10x faster for large N.
    Each graph: connected backbone (random spanning tree) + extra random edges.
    Motif labels match the original generator distribution.
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()

    with open(path, "w", encoding="utf-8", buffering=1 << 20) as f:  # 1MB write buffer
        for gid in range(n):
            f.write(f"t # {gid}\n")

            # vertex labels
            vlabels = [rng.choice(VERTEX_LABELS) for _ in range(VERTICES)]
            for vid, lbl in enumerate(vlabels):
                f.write(f"v {vid} {lbl}\n")

            # connected backbone (random spanning tree)
            written_edges: set[tuple[int, int]] = set()
            for v in range(1, VERTICES):
                u = rng.randrange(v)
                key = (min(u, v), max(u, v))
                written_edges.add(key)
                f.write(f"e {u} {v} {rng.choice(EDGE_LABELS)}\n")

            # extra random edges up to EDGES_TARGET
            attempts = 0
            while len(written_edges) < EDGES_TARGET and attempts < 50:
                u, v = rng.sample(range(VERTICES), 2)
                key = (min(u, v), max(u, v))
                if key not in written_edges:
                    written_edges.add(key)
                    f.write(f"e {u} {v} {rng.choice(EDGE_LABELS)}\n")
                attempts += 1

            f.write("\n")

            if gid > 0 and gid % 100_000 == 0:
                elapsed = time.perf_counter() - t0
                rate = gid / elapsed
                eta = (n - gid) / rate
                print(
                    f"  [{gid:>9,d}/{n:,}]  {elapsed:.1f}s elapsed  "
                    f"ETA {_fmt_time(eta)}  ({rate/1000:.0f}K graphs/s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    size_mb = path.stat().st_size / 1024**2
    print(f"  Generated {n:,} graphs -> {path.name} ({size_mb:.0f}MB) in {_fmt_time(elapsed)}")


# ── Single benchmark run ──────────────────────────────────────────────────────
def _run_benchmark(txt_path: Path, n: int) -> None:
    minsup = max(3, math.ceil(MINSUP_RATIO * n))
    print(f"\n{'='*65}")
    print(f"  N = {n:,}  |  minsup = {minsup} ({MINSUP_RATIO*100:.0f}%)  |  max_edges = {MAX_EDGES}")
    print(f"{'='*65}")

    # Stage 1: load
    print("Stage 1: Loading graphs into memory…", flush=True)
    tracemalloc.start()
    t_load0 = time.perf_counter()
    graphs = load_spmf_graphs(txt_path)
    t_load1 = time.perf_counter()
    _, load_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  Loaded {len(graphs):,} graphs in {_fmt_time(t_load1-t_load0)}  peak RAM: {_fmt_mem(load_peak)}")

    # Stage 2: gSpan
    print("Stage 2: gSpan…", flush=True)
    tracemalloc.start()
    t0 = time.perf_counter()
    gspan_pats = gspan(graphs, minsup=minsup, max_edges=MAX_EDGES)
    t1 = time.perf_counter()
    _, gspan_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  gSpan:  {len(gspan_pats)} patterns  {_fmt_time(t1-t0)}  peak RAM: {_fmt_mem(gspan_peak)}")

    # Stage 3: cgSpan
    print("Stage 3: cgSpan…", flush=True)
    tracemalloc.start()
    t0 = time.perf_counter()
    cgspan_pats = cgspan(graphs, minsup=minsup, max_edges=MAX_EDGES)
    t1 = time.perf_counter()
    _, cgspan_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  cgSpan: {len(cgspan_pats)} patterns  {_fmt_time(t1-t0)}  peak RAM: {_fmt_mem(cgspan_peak)}")

    # Stage 4: TKG
    print("Stage 4: TKG…", flush=True)
    tracemalloc.start()
    t0 = time.perf_counter()
    tkg_pats = tkg(graphs, k=K, max_edges=MAX_EDGES)
    t1 = time.perf_counter()
    _, tkg_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"  TKG:    {len(tkg_pats)} patterns  {_fmt_time(t1-t0)}  peak RAM: {_fmt_mem(tkg_peak)}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data" / "generated"
    data_dir.mkdir(parents=True, exist_ok=True)

    overall_start = time.perf_counter()

    for n in MILESTONES:
        txt = data_dir / f"large_g{n:07d}_v{VERTICES}_e{EDGES_TARGET}_seed{SEED}.txt"
        if not txt.exists():
            print(f"\nGenerating {n:,} graphs (fast writer)…")
            _generate_spmf_fast(txt, n)
        else:
            size_mb = txt.stat().st_size / 1024**2
            print(f"\nFile exists: {txt.name} ({size_mb:.0f}MB) — skipping generation.")
        _run_benchmark(txt, n)

    total = time.perf_counter() - overall_start
    print(f"\nTotal wall time: {_fmt_time(total)}")
