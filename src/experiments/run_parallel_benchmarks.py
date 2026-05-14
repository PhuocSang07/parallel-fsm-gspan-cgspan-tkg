"""Parallel-vs-sequential benchmark sweep for gSpan, cgSpan, TKG.

Sweeps (algo, strategy, dataset, workers, minsup); reports median runtime;
computes speedup = T_seq / T_parallel.

Presets (--scale flag):
  quick  — synth_100/300 + large_1k, MAX_EDGES=3, 1 run/config (smoke test)
  default— small + medium (up to 5k), MAX_EDGES=3, 3 runs/config
  full   — adds 10k, 100k, 500k, 1M; MAX_EDGES=3; 1 run/config; TKG
           uses adaptive minsup_floor (5% of |DB|) to stay tractable
  paper  — full + 3 runs/config + MAX_EDGES in {3, 5} (long-running)

SPMF real datasets in data/spmf/{Chemical_340,Compound_422,NCI-H23}.txt
are auto-detected and added to every preset.

Resumable: existing CSV rows are skipped on re-run.

Run:
    python -m src.experiments.run_parallel_benchmarks                  # default
    python -m src.experiments.run_parallel_benchmarks --scale quick
    python -m src.experiments.run_parallel_benchmarks --scale full
    python -m src.experiments.run_parallel_benchmarks --scale paper
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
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
# Sweep configuration via presets (see --scale flag).
# ─────────────────────────────────────────────────────────────────────────────


def _build_synth_dataset_list(sizes: List[int]) -> List[Tuple[str, str]]:
    """Map list of graph counts → (label, path) tuples, skipping missing files."""
    out: List[Tuple[str, str]] = []
    for n in sizes:
        if n < 1000:
            # synth_g050…300 are committed to git under this naming
            label = f"synth_{n:03d}"
            path = f"data/generated/synth_g{n:03d}_v10_e12_seed42.txt"
        else:
            label = f"large_{n // 1000}k" if n < 1_000_000 else f"large_{n // 1_000_000}M"
            path = f"data/generated/large_g{n:07d}_v10_e12_seed42.txt"
        if (_ROOT / path).exists():
            out.append((label, path))
        else:
            print(f"  (skip: {path} not present — run prepare_benchmark_data.py)")
    return out


def _attach_spmf(datasets: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Auto-append SPMF real datasets if user has placed them in data/spmf/."""
    out = list(datasets)
    for spmf_name in ("Chemical_340", "Compound_422", "NCI-H23"):
        p = _ROOT / "data" / "spmf" / f"{spmf_name}.txt"
        if p.exists():
            out.append((spmf_name, f"data/spmf/{spmf_name}.txt"))
    return out


@dataclass
class Preset:
    name: str
    synth_sizes: List[int]
    minsup_ratios: List[float]
    workers_sweep: List[int]
    max_edges_values: List[int]
    runs_per_config: int
    tkg_floor_ratio: float  # 0.0 = brute force minsup=1; e.g. 0.05 = 5 %


PRESETS = {
    "quick": Preset(
        name="quick",
        synth_sizes=[100, 300, 1000],
        minsup_ratios=[0.15],
        workers_sweep=[1, 2, 4],
        max_edges_values=[3],
        runs_per_config=1,
        tkg_floor_ratio=0.10,
    ),
    "default": Preset(
        name="default",
        synth_sizes=[100, 300, 1000, 5000],
        minsup_ratios=[0.15, 0.20],
        workers_sweep=[1, 2, 4, 8],
        max_edges_values=[3],
        runs_per_config=3,
        tkg_floor_ratio=0.05,
    ),
    "full": Preset(
        name="full",
        synth_sizes=[1000, 10_000, 100_000, 500_000, 1_000_000],
        minsup_ratios=[0.15],
        workers_sweep=[1, 2, 4, 8],
        max_edges_values=[3],
        runs_per_config=1,
        tkg_floor_ratio=0.05,
    ),
    "paper": Preset(
        name="paper",
        synth_sizes=[1000, 10_000, 100_000, 500_000, 1_000_000],
        minsup_ratios=[0.10, 0.15],
        workers_sweep=[1, 2, 4, 8, 16],
        max_edges_values=[3, 5],
        runs_per_config=3,
        tkg_floor_ratio=0.05,
    ),
}

TKG_K = 10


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


def _median_time(fn: Callable, *args, runs: int, **kwargs) -> Tuple[int, float]:
    times: List[float] = []
    last_result = None
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return len(last_result), statistics.median(times)


# ─────────────────────────────────────────────────────────────────────────────
# Per-algorithm wrappers — uniform signature for the sweep loop.
# TKG variants accept an adaptive minsup_floor to keep large-DB runs tractable.
# ─────────────────────────────────────────────────────────────────────────────


def _seq_caller(algo: str):
    if algo == "gspan":
        return lambda g, m, me, _w: gspan(g, m, me)
    if algo == "cgspan":
        return lambda g, m, me, _w: cgspan(g, m, me)
    if algo == "tkg":
        return lambda g, _m, me, _w: tkg(g, k=TKG_K, max_edges=me)
    raise ValueError(algo)


def _task_caller(algo: str, tkg_floor: int):
    if algo == "gspan":
        return lambda g, m, me, w: gspan_task_parallel(g, m, me, workers=w)
    if algo == "cgspan":
        return lambda g, m, me, w: cgspan_task_parallel(g, m, me, workers=w)
    if algo == "tkg":
        return lambda g, _m, me, w: tkg_task_parallel(
            g, k=TKG_K, max_edges=me, workers=w, minsup_floor=tkg_floor
        )
    raise ValueError(algo)


def _data_caller(algo: str, tkg_floor: int):
    if algo == "gspan":
        return lambda g, m, me, w: gspan_data_parallel(g, m, me, workers=w)
    if algo == "cgspan":
        return lambda g, m, me, w: cgspan_data_parallel(g, m, me, workers=w)
    if algo == "tkg":
        return lambda g, _m, me, w: tkg_data_parallel(
            g, k=TKG_K, max_edges=me, workers=w, minsup_floor=tkg_floor
        )
    raise ValueError(algo)


# ─────────────────────────────────────────────────────────────────────────────
# Sweep
# ─────────────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=list(PRESETS), default="default",
                        help="Preset (default: %(default)s)")
    parser.add_argument("--algos", nargs="+",
                        choices=["gspan", "cgspan", "tkg"],
                        default=["gspan", "cgspan", "tkg"],
                        help="Subset of algorithms to bench")
    parser.add_argument("--no-spmf", action="store_true",
                        help="Skip auto-appending SPMF real datasets")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    preset = PRESETS[args.scale]
    print(f"=== Preset: {preset.name} ===")
    print(f"  synth_sizes     = {preset.synth_sizes}")
    print(f"  minsup_ratios   = {preset.minsup_ratios}")
    print(f"  workers_sweep   = {preset.workers_sweep}")
    print(f"  max_edges       = {preset.max_edges_values}")
    print(f"  runs_per_config = {preset.runs_per_config}")
    print(f"  tkg_floor_ratio = {preset.tkg_floor_ratio}")
    print(f"  algos           = {args.algos}")

    datasets = _build_synth_dataset_list(preset.synth_sizes)
    if not args.no_spmf:
        datasets = _attach_spmf(datasets)
    if not datasets:
        print("ERROR: no datasets found. Run prepare_benchmark_data.py first.")
        return 1
    print(f"  datasets        = {[d[0] for d in datasets]}")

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

    for ds_name, ds_path in datasets:
        graphs = load_spmf_graphs(_ROOT / ds_path)
        n = len(graphs)
        tkg_floor = max(2, math.ceil(preset.tkg_floor_ratio * n)) if preset.tkg_floor_ratio > 0 else 1

        for ratio in preset.minsup_ratios:
            minsup_abs = max(2, math.ceil(ratio * n))
            for max_edges in preset.max_edges_values:

                for algo in args.algos:
                    seq_key = (algo, "seq", ds_name, round(ratio, 4), 1, max_edges)
                    if seq_key not in done:
                        fn = _seq_caller(algo)
                        pats, sec = _median_time(fn, graphs, minsup_abs, max_edges, 1,
                                                  runs=preset.runs_per_config)
                        row = Row(algo, "seq", ds_name, n, ratio, minsup_abs, 1,
                                  max_edges, pats, sec, preset.runs_per_config)
                        _append_row(csv_path, row)
                        done.add(seq_key)
                        print(f"  {algo:6s} seq  ds={ds_name:14s} "
                              f"m={ratio:.2f} me={max_edges} | "
                              f"{pats:4d}p / {sec:.3f}s")

                    for strat, factory in (("task", _task_caller), ("data", _data_caller)):
                        for w in preset.workers_sweep:
                            key = (algo, strat, ds_name, round(ratio, 4), w, max_edges)
                            if key in done:
                                continue
                            fn = factory(algo, tkg_floor)
                            pats, sec = _median_time(fn, graphs, minsup_abs, max_edges, w,
                                                      runs=preset.runs_per_config)
                            row = Row(algo, strat, ds_name, n, ratio, minsup_abs, w,
                                      max_edges, pats, sec, preset.runs_per_config)
                            _append_row(csv_path, row)
                            done.add(key)
                            print(f"  {algo:6s} {strat:4s} ds={ds_name:14s} "
                                  f"m={ratio:.2f} me={max_edges} w={w} | "
                                  f"{pats:4d}p / {sec:.3f}s")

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
