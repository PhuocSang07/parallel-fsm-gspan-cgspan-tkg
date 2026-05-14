"""Correctness check: cgspan_task_parallel & cgspan_data_parallel == cgspan."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.cgspan.cgspan import cgspan
from src.cgspan.cgspan_parallel import cgspan_data_parallel, cgspan_task_parallel
from src.common.spmf_io import load_spmf_graphs


def _canonical_set(patterns):
    return {tuple(p.dfs_code) for p in patterns}


DATASETS = [
    "data/generated/synth_g050_v10_e12_seed42.txt",
    "data/generated/synth_g100_v10_e12_seed42.txt",
    "data/generated/synth_g200_v10_e12_seed42.txt",
    "data/generated/synth_g300_v10_e12_seed42.txt",
]


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    all_ok = True
    cases = 0
    fails = 0

    for ds in DATASETS:
        graphs = load_spmf_graphs(root / ds)
        n = len(graphs)
        for ratio in (0.10, 0.15, 0.20):
            minsup = max(2, int(ratio * n))
            for max_edges in (3, 5):
                seq_set = _canonical_set(cgspan(graphs, minsup, max_edges))
                for workers in (2, 4):
                    cases += 1
                    tp = _canonical_set(
                        cgspan_task_parallel(graphs, minsup, max_edges, workers)
                    )
                    dp = _canonical_set(
                        cgspan_data_parallel(graphs, minsup, max_edges, workers)
                    )
                    ok = tp == seq_set and dp == seq_set
                    if not ok:
                        all_ok = False
                        fails += 1
                        print(
                            f"FAIL ds={Path(ds).name} m={minsup} me={max_edges} w={workers} "
                            f"seq={len(seq_set)} tp={len(tp)} dp={len(dp)}"
                        )
                        print(f"  tp-only: {(tp - seq_set) | (seq_set - tp)}")
                        print(f"  dp-only: {(dp - seq_set) | (seq_set - dp)}")
                    else:
                        print(
                            f"OK   ds={Path(ds).name} m={minsup} me={max_edges} w={workers} "
                            f"closed={len(seq_set)}"
                        )

    print(f"\n{cases} cases; {fails} failures.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
