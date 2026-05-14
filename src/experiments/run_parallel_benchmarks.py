"""Parallel-vs-sequential benchmark sweep for gSpan, cgSpan, TKG.

Sweeps (algo, strategy, dataset, workers, minsup); 3 runs/config; reports
median runtime; computes speedup = T_seq / T_parallel.

Outputs:
  results/benchmarks/parallel_summary.csv
  results/figures/parallel_speedup_<dataset>.png
  results/figures/parallel_scalability_<algo>.png
  results/figures/parallel_strategy_compare.png

Resumable: existing CSV rows are skipped on re-run.

Run:
    python -m src.experiments.run_parallel_benchmarks
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from src.cgspan.cgspan import cgspan
from src.cgspan.cgspan_parallel import cgspan_data_parallel, cgspan_task_parallel
from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import gspan
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel
from src.tkg.tkg import tkg
from src.tkg.tkg_parallel import tkg_data_parallel, tkg_task_parallel


# ─────────────────────────────────────────────────────────────────────────────
# Sweep configuration — tractable defaults; scale up by editing these.
# ─────────────────────────────────────────────────────────────────────────────

DATASETS = [
    ("synth_100", "data/generated/synth_g100_v10_e12_seed42.txt"),
    ("synth_300", "data/generated/synth_g300_v10_e12_seed42.txt"),
    ("large_1k",  "data/generated/large_g01000_v10_e12_seed42.txt"),
]

# Optional: add SPMF real datasets when present (manual download → data/spmf/)
for spmf_name in ("Chemical_340", "Compound_422", "NCI-H23"):
    p = _ROOT / "data" / "spmf" / f"{spmf_name}.txt"
    if p.exists():
        DATASETS.append((spmf_name, f"data/spmf/{spmf_name}.txt"))

MINSUP_RATIOS = [0.15, 0.20]
WORKERS_SWEEP = [1, 2, 4, 8]
MAX_EDGES = 3
TKG_K = 10
RUNS_PER_CONFIG = 3


@dataclass
class Row:
    algo: str
    strategy: str
    dataset: str
    n_graphs: int
    minsup_ratio: float
    minsup_abs: int
    workers: int
    max_edges: int
    patterns: int
    median_sec: float
    runs: int


def _row_key(r: Row) -> Tuple:
    return (r.algo, r.strategy, r.dataset, r.minsup_ratio, r.workers, r.max_edges)


def _load_existing(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(
        zip(
            df["algo"],
            df["strategy"],
            df["dataset"],
            df["minsup_ratio"].round(4),
            df["workers"],
            df["max_edges"],
        )
    )


def _median_time(fn: Callable, *args, runs: int = RUNS_PER_CONFIG, **kwargs) -> Tuple[int, float]:
    times: List[float] = []
    last_result = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return len(last_result), statistics.median(times)


# ─────────────────────────────────────────────────────────────────────────────
# Per-algorithm wrappers — uniform signature for the sweep loop.
# ─────────────────────────────────────────────────────────────────────────────


def _seq_caller(algo: str):
    if algo == "gspan":
        return lambda g, m, me, _w: gspan(g, m, me)
    if algo == "cgspan":
        return lambda g, m, me, _w: cgspan(g, m, me)
    if algo == "tkg":
        return lambda g, m, me, _w: tkg(g, k=TKG_K, max_edges=me)
    raise ValueError(algo)


def _task_caller(algo: str):
    if algo == "gspan":
        return lambda g, m, me, w: gspan_task_parallel(g, m, me, workers=w)
    if algo == "cgspan":
        return lambda g, m, me, w: cgspan_task_parallel(g, m, me, workers=w)
    if algo == "tkg":
        return lambda g, m, me, w: tkg_task_parallel(g, k=TKG_K, max_edges=me, workers=w)
    raise ValueError(algo)


def _data_caller(algo: str):
    if algo == "gspan":
        return lambda g, m, me, w: gspan_data_parallel(g, m, me, workers=w)
    if algo == "cgspan":
        return lambda g, m, me, w: cgspan_data_parallel(g, m, me, workers=w)
    if algo == "tkg":
        return lambda g, m, me, w: tkg_data_parallel(g, k=TKG_K, max_edges=me, workers=w)
    raise ValueError(algo)


# ─────────────────────────────────────────────────────────────────────────────
# Sweep
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    bench_dir = _ROOT / "results" / "benchmarks"
    fig_dir = _ROOT / "results" / "figures"
    bench_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = bench_dir / "parallel_summary.csv"
    done = _load_existing(csv_path)

    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "algo", "strategy", "dataset", "n_graphs",
                "minsup_ratio", "minsup_abs", "workers", "max_edges",
                "patterns", "median_sec", "runs",
            ])

    for ds_name, ds_path in DATASETS:
        graphs = load_spmf_graphs(_ROOT / ds_path)
        n = len(graphs)
        for ratio in MINSUP_RATIOS:
            minsup_abs = max(2, math.ceil(ratio * n))

            for algo in ("gspan", "cgspan", "tkg"):
                # Sequential reference (only once per algo × dataset × minsup)
                seq_key = (algo, "seq", ds_name, round(ratio, 4), 1, MAX_EDGES)
                if seq_key not in done:
                    fn = _seq_caller(algo)
                    pats, sec = _median_time(fn, graphs, minsup_abs, MAX_EDGES, 1)
                    row = Row(algo, "seq", ds_name, n, ratio, minsup_abs, 1,
                              MAX_EDGES, pats, sec, RUNS_PER_CONFIG)
                    _append_row(csv_path, row)
                    done.add(seq_key)
                    print(f"  {algo:6s} seq  ds={ds_name:14s} m={ratio:.2f} | "
                          f"{pats:4d}p / {sec:.3f}s")

                # Parallel variants
                for strat, caller_factory in (("task", _task_caller),
                                              ("data", _data_caller)):
                    for w in WORKERS_SWEEP:
                        key = (algo, strat, ds_name, round(ratio, 4), w, MAX_EDGES)
                        if key in done:
                            continue
                        fn = caller_factory(algo)
                        pats, sec = _median_time(fn, graphs, minsup_abs, MAX_EDGES, w)
                        row = Row(algo, strat, ds_name, n, ratio, minsup_abs, w,
                                  MAX_EDGES, pats, sec, RUNS_PER_CONFIG)
                        _append_row(csv_path, row)
                        done.add(key)
                        print(f"  {algo:6s} {strat:4s} ds={ds_name:14s} "
                              f"m={ratio:.2f} w={w} | {pats:4d}p / {sec:.3f}s")

    _plot_all(csv_path, fig_dir)
    print(f"\nDone. CSV: {csv_path}\nFigures: {fig_dir}")
    return 0


def _append_row(csv_path: Path, r: Row) -> None:
    with open(csv_path, "a", newline="") as f:
        csv.writer(f).writerow([
            r.algo, r.strategy, r.dataset, r.n_graphs,
            r.minsup_ratio, r.minsup_abs, r.workers, r.max_edges,
            r.patterns, round(r.median_sec, 4), r.runs,
        ])


# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────


def _plot_all(csv_path: Path, fig_dir: Path) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    # Speedup table: T_seq / T_parallel per (algo, dataset, minsup)
    seq = df[df["strategy"] == "seq"][
        ["algo", "dataset", "minsup_ratio", "median_sec"]
    ].rename(columns={"median_sec": "seq_sec"})
    par = df[df["strategy"] != "seq"].merge(
        seq, on=["algo", "dataset", "minsup_ratio"], how="left"
    )
    par["speedup"] = par["seq_sec"] / par["median_sec"]

    # Chart 1: speedup vs workers, one chart per dataset, lines per algo×strategy
    for ds in par["dataset"].unique():
        sub = par[par["dataset"] == ds]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for (algo, strat), g in sub.groupby(["algo", "strategy"]):
            g = g.groupby("workers", as_index=False)["speedup"].mean().sort_values("workers")
            ax.plot(g["workers"], g["speedup"], marker="o", linewidth=2,
                    label=f"{algo}-{strat}")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Workers")
        ax.set_ylabel("Speedup (T_seq / T_parallel)")
        ax.set_title(f"Speedup vs Workers — {ds}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = fig_dir / f"parallel_speedup_{ds}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)

    # Chart 2: scalability — runtime vs n_graphs, per algo, three lines (seq/task/data)
    for algo in df["algo"].unique():
        sub = df[df["algo"] == algo]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for strat, g in sub.groupby("strategy"):
            # For parallel: pick workers=4 if present, else max
            if strat != "seq":
                if 4 in g["workers"].values:
                    g = g[g["workers"] == 4]
                else:
                    g = g[g["workers"] == g["workers"].max()]
            agg = g.groupby("n_graphs", as_index=False)["median_sec"].mean().sort_values("n_graphs")
            ax.plot(agg["n_graphs"], agg["median_sec"], marker="o", linewidth=2,
                    label=strat)
        ax.set_xlabel("Số lượng đồ thị")
        ax.set_ylabel("Thời gian (giây)")
        ax.set_title(f"Scalability — {algo}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = fig_dir / f"parallel_scalability_{algo}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)

    # Chart 3: strategy comparison — bar chart of best speedup per (algo, strategy)
    if not par.empty:
        best = par.groupby(["algo", "strategy"], as_index=False)["speedup"].max()
        fig, ax = plt.subplots(figsize=(8, 5))
        algos = sorted(best["algo"].unique())
        strategies = sorted(best["strategy"].unique())
        width = 0.35
        x = range(len(algos))
        for i, strat in enumerate(strategies):
            vals = [
                float(best[(best["algo"] == a) & (best["strategy"] == strat)]["speedup"].iloc[0])
                if not best[(best["algo"] == a) & (best["strategy"] == strat)].empty else 0
                for a in algos
            ]
            offset = (i - (len(strategies) - 1) / 2) * width
            ax.bar([xi + offset for xi in x], vals, width, label=strat)
        ax.set_xticks(list(x))
        ax.set_xticklabels(algos)
        ax.set_ylabel("Best speedup")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_title("Best speedup per algorithm × strategy")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        out = fig_dir / "parallel_strategy_compare.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
