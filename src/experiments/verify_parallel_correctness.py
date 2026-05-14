"""Consolidated correctness harness for parallel FSM (Phase 7).

Runs every (algorithm × strategy × dataset × params) combination and asserts
parallel output equals sequential output. Exit code 0 = all pass, ≥1 = fail.

Usage:
    python -m src.experiments.verify_parallel_correctness                # full
    python -m src.experiments.verify_parallel_correctness --quick        # subset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cgspan.cgspan import cgspan
from src.cgspan.cgspan_parallel import cgspan_data_parallel, cgspan_task_parallel
from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import gspan
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel
from src.tkg.tkg import tkg
from src.tkg.tkg_parallel import tkg_data_parallel, tkg_task_parallel


# ─────────────────────────────────────────────────────────────────────────────
# Canonical set keys per algorithm (for pattern-set equality)
# ─────────────────────────────────────────────────────────────────────────────


def _gspan_key(patterns):
    keys = set()
    for p in patterns:
        if p.vertex_label is not None:
            keys.add(("V", p.vertex_label))
        else:
            keys.add(("E", tuple(p.dfs_code)))
    return keys


def _cgspan_key(patterns):
    return {tuple(p.dfs_code) for p in patterns}


def _tkg_key(patterns):
    keys = set()
    for p in patterns:
        if p.vertex_label is not None:
            keys.add(("V", p.vertex_label, p.support))
        else:
            keys.add(("E", tuple(p.dfs_code), p.support))
    return keys


# ─────────────────────────────────────────────────────────────────────────────
# Test matrix
# ─────────────────────────────────────────────────────────────────────────────


DATASETS_FULL = [
    "data/generated/synth_g050_v10_e12_seed42.txt",
    "data/generated/synth_g100_v10_e12_seed42.txt",
    "data/generated/synth_g200_v10_e12_seed42.txt",
    "data/generated/synth_g300_v10_e12_seed42.txt",
]
DATASETS_QUICK = [DATASETS_FULL[0], DATASETS_FULL[1]]

MAX_EDGES_FULL = [3, 5]
MAX_EDGES_QUICK = [3]
MINSUP_RATIOS_FULL = [0.10, 0.15, 0.20]
MINSUP_RATIOS_QUICK = [0.15]
WORKERS_FULL = [2, 4]
WORKERS_QUICK = [2]
TKG_K_FULL = [5, 10]
TKG_K_QUICK = [10]


def _check_pair(name: str, seq_set, par_set) -> bool:
    if seq_set == par_set:
        return True
    only_par = par_set - seq_set
    only_seq = seq_set - par_set
    print(f"  FAIL {name}: par_only={len(only_par)} seq_only={len(only_seq)}")
    return False


def _run_gspan_suite(datasets, minsup_ratios, max_edges_values, workers_values) -> Tuple[int, int]:
    cases, fails = 0, 0
    for ds in datasets:
        graphs = load_spmf_graphs(_ROOT / ds)
        n = len(graphs)
        for ratio in minsup_ratios:
            minsup = max(2, int(ratio * n))
            for max_edges in max_edges_values:
                seq = _gspan_key(gspan(graphs, minsup, max_edges))
                for w in workers_values:
                    cases += 2
                    tp_ok = _check_pair(
                        f"gspan-task ds={Path(ds).name} m={minsup} me={max_edges} w={w}",
                        seq, _gspan_key(gspan_task_parallel(graphs, minsup, max_edges, w)),
                    )
                    dp_ok = _check_pair(
                        f"gspan-data ds={Path(ds).name} m={minsup} me={max_edges} w={w}",
                        seq, _gspan_key(gspan_data_parallel(graphs, minsup, max_edges, w)),
                    )
                    fails += (not tp_ok) + (not dp_ok)
    return cases, fails


def _run_cgspan_suite(datasets, minsup_ratios, max_edges_values, workers_values) -> Tuple[int, int]:
    cases, fails = 0, 0
    for ds in datasets:
        graphs = load_spmf_graphs(_ROOT / ds)
        n = len(graphs)
        for ratio in minsup_ratios:
            minsup = max(2, int(ratio * n))
            for max_edges in max_edges_values:
                seq = _cgspan_key(cgspan(graphs, minsup, max_edges))
                for w in workers_values:
                    cases += 2
                    tp_ok = _check_pair(
                        f"cgspan-task ds={Path(ds).name} m={minsup} me={max_edges} w={w}",
                        seq, _cgspan_key(cgspan_task_parallel(graphs, minsup, max_edges, w)),
                    )
                    dp_ok = _check_pair(
                        f"cgspan-data ds={Path(ds).name} m={minsup} me={max_edges} w={w}",
                        seq, _cgspan_key(cgspan_data_parallel(graphs, minsup, max_edges, w)),
                    )
                    fails += (not tp_ok) + (not dp_ok)
    return cases, fails


def _run_tkg_suite(datasets, ks, max_edges_values, workers_values) -> Tuple[int, int]:
    cases, fails = 0, 0
    for ds in datasets:
        graphs = load_spmf_graphs(_ROOT / ds)
        for k in ks:
            for max_edges in max_edges_values:
                seq = _tkg_key(tkg(graphs, k=k, max_edges=max_edges))
                for w in workers_values:
                    cases += 2
                    tp_ok = _check_pair(
                        f"tkg-task ds={Path(ds).name} k={k} me={max_edges} w={w}",
                        seq, _tkg_key(tkg_task_parallel(graphs, k=k, max_edges=max_edges, workers=w)),
                    )
                    dp_ok = _check_pair(
                        f"tkg-data ds={Path(ds).name} k={k} me={max_edges} w={w}",
                        seq, _tkg_key(tkg_data_parallel(graphs, k=k, max_edges=max_edges, workers=w)),
                    )
                    fails += (not tp_ok) + (not dp_ok)
    return cases, fails


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Smaller test matrix (faster)")
    args = parser.parse_args()

    if args.quick:
        datasets = DATASETS_QUICK
        minsup = MINSUP_RATIOS_QUICK
        max_edges_values = MAX_EDGES_QUICK
        workers_values = WORKERS_QUICK
        ks = TKG_K_QUICK
    else:
        datasets = DATASETS_FULL
        minsup = MINSUP_RATIOS_FULL
        max_edges_values = MAX_EDGES_FULL
        workers_values = WORKERS_FULL
        ks = TKG_K_FULL

    print("=== gSpan ===")
    g_cases, g_fails = _run_gspan_suite(datasets, minsup, max_edges_values, workers_values)
    print(f"  {g_cases} cases, {g_fails} failures")

    print("=== cgSpan ===")
    c_cases, c_fails = _run_cgspan_suite(datasets, minsup, max_edges_values, workers_values)
    print(f"  {c_cases} cases, {c_fails} failures")

    print("=== TKG ===")
    t_cases, t_fails = _run_tkg_suite(datasets, ks, max_edges_values, workers_values)
    print(f"  {t_cases} cases, {t_fails} failures")

    total_cases = g_cases + c_cases + t_cases
    total_fails = g_fails + c_fails + t_fails
    print(f"\n=== TOTAL: {total_cases} cases, {total_fails} failures ===")

    return 0 if total_fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
