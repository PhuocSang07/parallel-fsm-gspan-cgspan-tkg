"""Shared multiprocessing utilities for parallel FSM variants.

Worker-DB pattern: on Windows the `spawn` start method pickles task args
each call. If the graph DB is passed via task args it is re-pickled per
task — kills speedup. We pickle the DB ONCE via the pool initializer
and stash it in a worker-local module global; tasks read it via
`get_worker_db()`.

Usage:
    from src.common.parallel_utils import make_pool, get_worker_db

    def _worker_task(arg):
        graphs = get_worker_db()
        # ... use graphs ...
        return result

    with make_pool(workers=4, graphs=db) as pool:
        results = list(pool.imap_unordered(_worker_task, tasks))

Worker tasks MUST be top-level module functions (picklable by `spawn`).
Caller MUST be guarded by `if __name__ == "__main__":` on Windows.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from multiprocessing import Pool, get_context
from typing import Callable, List, Optional, Tuple, TypeVar

from src.common.graph import Graph

_WORKER_DB: Optional[List[Graph]] = None


def _init_worker(graphs: List[Graph]) -> None:
    """Pool initializer — runs once per worker process."""
    global _WORKER_DB
    _WORKER_DB = graphs


def get_worker_db() -> List[Graph]:
    """Read the worker-local graph DB. Must be called inside a pool task."""
    if _WORKER_DB is None:
        raise RuntimeError(
            "Worker DB not initialised. Did you create the Pool via make_pool()?"
        )
    return _WORKER_DB


@contextmanager
def make_pool(workers: int, graphs: List[Graph]):
    """Context-managed Pool with the graph DB pre-loaded into every worker.

    Uses `spawn` explicitly so behaviour matches Windows on all platforms.
    """
    ctx = get_context("spawn")
    pool = ctx.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(graphs,),
    )
    try:
        yield pool
    finally:
        pool.close()
        pool.join()


T = TypeVar("T")


def timed(fn: Callable[..., T], *args, **kwargs) -> Tuple[T, float]:
    """Call fn(*args, **kwargs) and return (result, elapsed_seconds)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0
