"""Correctness check: tkg_task_parallel & tkg_data_parallel == sequential tkg."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.spmf_io import load_spmf_graphs
from src.tkg.tkg import tkg
from src.tkg.tkg_parallel import tkg_data_parallel, tkg_task_parallel


def _canonical_set(patterns):
    keys = set()
    for p in patterns:
        if p.vertex_label is not None:
            keys.add(("V", p.vertex_label, p.support))
        else:
            keys.add(("E", tuple(p.dfs_code), p.support))
    return keys


DATASETS = [
    "data/generated/synth_g050_v10_e12_seed42.txt",
    "data/generated/synth_g100_v10_e12_seed42.txt",
    "data/generated/synth_g200_v10_e12_seed42.txt",
]


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    all_ok = True
    cases = 0
    fails = 0

    for ds in DATASETS:
        graphs = load_spmf_graphs(root / ds)
        for k in (5, 10):
            for max_edges in (3,):
                seq_set = _canonical_set(tkg(graphs, k=k, max_edges=max_edges))
                for workers in (2, 4):
                    cases += 1
                    tp = _canonical_set(
                        tkg_task_parallel(graphs, k=k, max_edges=max_edges, workers=workers)
                    )
                    dp = _canonical_set(
                        tkg_data_parallel(graphs, k=k, max_edges=max_edges, workers=workers)
                    )
                    ok = tp == seq_set and dp == seq_set
                    if not ok:
                        all_ok = False
                        fails += 1
                        print(
                            f"FAIL ds={Path(ds).name} k={k} me={max_edges} w={workers} "
                            f"seq={len(seq_set)} tp={len(tp)} dp={len(dp)}"
                        )
                        print(f"  tp diff: {(tp ^ seq_set) - set()}")
                    else:
                        print(
                            f"OK   ds={Path(ds).name} k={k} me={max_edges} w={workers} "
                            f"topk={len(seq_set)}"
                        )

    print(f"\n{cases} cases; {fails} failures.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
