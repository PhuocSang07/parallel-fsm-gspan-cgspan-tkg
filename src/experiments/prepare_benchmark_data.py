"""Regenerate large synthetic graph datasets used by the parallel benchmark.

Seed and graph parameters mirror the small datasets committed to git.
Idempotent: skips a file if it already exists.

Usage:
    python -m src.experiments.prepare_benchmark_data            # default sizes
    python -m src.experiments.prepare_benchmark_data --sizes 10000 100000
    python -m src.experiments.prepare_benchmark_data --force    # regenerate
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.spmf_graph_io import write_spmf_graphs
from src.synthetic.generate_graph_datasets import DatasetSpec, generate_dataset

VERTICES = 10
EDGES = 12
SEED = 42
DEFAULT_SIZES = [10_000, 100_000, 500_000, 1_000_000]


def _path_for(n: int, out_dir: Path) -> Path:
    return out_dir / f"large_g{n:07d}_v{VERTICES}_e{EDGES}_seed{SEED}.txt"


def generate_one(n: int, out_dir: Path, force: bool = False) -> None:
    out = _path_for(n, out_dir)
    if out.exists() and not force:
        print(f"  skip  {out.name} (exists)")
        return
    spec = DatasetSpec(
        name=out.stem,
        graph_count=n,
        vertices_per_graph=VERTICES,
        edges_per_graph=EDGES,
        seed=SEED,
    )
    t0 = time.perf_counter()
    graphs = generate_dataset(spec)
    write_spmf_graphs(out, graphs)
    elapsed = time.perf_counter() - t0
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"  wrote {out.name}  ({elapsed:.1f}s, {size_mb:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="Graph counts to generate")
    parser.add_argument("--out", default="data/generated",
                        help="Output directory (default: data/generated)")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate even if file exists")
    args = parser.parse_args()

    out_dir = _ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating sizes {args.sizes} into {out_dir}")
    for n in args.sizes:
        generate_one(n, out_dir, force=args.force)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
