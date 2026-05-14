"""Correctness check: gspan_task_parallel & gspan_data_parallel == sequential gspan.

Run:
    python -m src.experiments.verify_gspan_parallel
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.spmf_io import load_spmf_graphs
from src.gspan.gspan import FreqPattern, gspan
from src.gspan.gspan_parallel import gspan_data_parallel, gspan_task_parallel


def _canonical_set(patterns):
    """Canonical key per pattern for set equality."""
    keys = set()
    for p in patterns:
        if p.vertex_label is not None:
            keys.add(("V", p.vertex_label))
        else:
            keys.add(("E", tuple(p.dfs_code)))
    return keys


DATASETS = [
    "data/generated/synth_g050_v10_e12_seed42.txt",
    "data/generated/synth_g100_v10_e12_seed42.txt",
    "data/generated/synth_g200_v10_e12_seed42.txt",
    "data/generated/synth_g300_v10_e12_seed42.txt",
]
MAX_EDGES_VALUES = [3, 5]
MINSUP_RATIOS = [0.10, 0.15, 0.20]
WORKERS_VALUES = [2, 4]


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    all_ok = True
    cases = 0
    fails = 0

    for ds in DATASETS:
        graphs = load_spmf_graphs(root / ds)
        n = len(graphs)
        for ratio in MINSUP_RATIOS:
            minsup = max(2, int(ratio * n))
            for max_edges in MAX_EDGES_VALUES:
                seq_set = _canonical_set(gspan(graphs, minsup, max_edges))
                for workers in WORKERS_VALUES:
                    cases += 1
                    tp_set = _canonical_set(
                        gspan_task_parallel(graphs, minsup, max_edges, workers)
                    )
                    dp_set = _canonical_set(
                        gspan_data_parallel(graphs, minsup, max_edges, workers)
                    )
                    tp_ok = tp_set == seq_set
                    dp_ok = dp_set == seq_set
                    if not (tp_ok and dp_ok):
                        all_ok = False
                        fails += 1
                        print(
                            f"FAIL ds={Path(ds).name} minsup={minsup} max_edges={max_edges} "
                            f"workers={workers} | task={tp_ok} data={dp_ok} "
                            f"seq={len(seq_set)} tp={len(tp_set)} dp={len(dp_set)}"
                        )
                        if not tp_ok:
                            print(f"  task-only:  {tp_set - seq_set}")
                            print(f"  seq-only:   {seq_set - tp_set}")
                        if not dp_ok:
                            print(f"  data-only:  {dp_set - seq_set}")
                            print(f"  seq-only:   {seq_set - dp_set}")
                    else:
                        print(
                            f"OK   ds={Path(ds).name} minsup={minsup} max_edges={max_edges} "
                            f"workers={workers} | patterns={len(seq_set)}"
                        )

    print(f"\n{cases} cases; {fails} failures.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
