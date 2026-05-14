"""Smoke test for src.common.parallel_utils — Phase 1 acceptance gate.

Verifies on Windows:
  - Pool spawns N workers
  - Each worker receives the graph DB via initializer
  - Worker tasks can read the worker-local DB

Run:
    python -m src.experiments.smoke_test_parallel_utils
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.graph import Graph
from src.common.parallel_utils import get_worker_db, make_pool


def _build_toy_db(n: int) -> list[Graph]:
    db: list[Graph] = []
    for gid in range(n):
        g = Graph(gid=gid)
        g.add_vertex(0, "A")
        g.add_vertex(1, "B")
        g.add_edge(0, 1, "x")
        db.append(g)
    return db


def _worker_probe(_unused: int) -> tuple[int, int]:
    db = get_worker_db()
    return len(db), sum(g.num_edges() for g in db)


def main() -> int:
    db = _build_toy_db(50)
    expected_len = len(db)
    expected_edges = sum(g.num_edges() for g in db)

    with make_pool(workers=4, graphs=db) as pool:
        results = list(pool.imap_unordered(_worker_probe, range(8)))

    all_ok = all(r == (expected_len, expected_edges) for r in results)
    print(f"workers ran 8 tasks; sample result: {results[0]}")
    print(f"expected ({expected_len}, {expected_edges}); all match: {all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
