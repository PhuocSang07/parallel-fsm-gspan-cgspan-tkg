# Parallel Frequent Subgraph Mining — Report Appendix

Companion to `MMDS_Midterm_Report_Frequent-Sub-graph-Mining.docx`.

Covers the parallel implementations of gSpan, cgSpan, and TKG, the
correctness gates, the benchmark methodology, and the honest analysis of
results. Paste sections into the DOCX as needed.

## 1. Scope

Parallel versions of three sequential FSM algorithms already present in
`src/`:

| Algorithm | Sequential module       | Parallel module                   |
|-----------|-------------------------|-----------------------------------|
| gSpan     | `src/gspan/gspan.py`    | `src/gspan/gspan_parallel.py`     |
| cgSpan    | `src/cgspan/cgspan.py`  | `src/cgspan/cgspan_parallel.py`   |
| TKG       | `src/tkg/tkg.py`        | `src/tkg/tkg_parallel.py`         |

Two strategies per algorithm:

- **Task-parallel** — partition the search space at the level of frequent
  1-edge seeds; each worker recurses independently on its seed.
- **Data-parallel** — partition the graph database into shards, mine each
  shard locally at a lowered minsup, union candidate patterns, re-verify
  global support on the full database in parallel.

Runtime: Python `multiprocessing.Pool` (`spawn` start method, stdlib only).
Shared utilities in `src/common/parallel_utils.py`.

## 2. Parallel Designs

### 2.1 Worker-DB pattern

The `spawn` start method on Windows pickles task arguments per call. If the
graph database were passed in task arguments, every task would re-pickle the
entire DB → speedup destroyed.

Mitigation: the database is pickled **once per worker** via the pool
initializer and stashed in a module-level global. Tasks read it via
`get_worker_db()`. See `src/common/parallel_utils.py:_init_worker`.

### 2.2 gSpan task-parallel

```
1. frequent_one_edge_seeds(graphs, minsup)          # sequential, one DB pass
2. Pool(workers, init=_init_worker, initargs=(graphs,))
3. pool.imap_unordered(_mine_one_seed, seeds)
4. flatten results; prepend single-vertex patterns
```

Each task runs the standard gSpan recursion (`_mine_subtree`) on its seed
against the worker-local full DB. No shared state during recursion → no
locks.

### 2.3 gSpan data-parallel (three-phase)

```
Phase A — local mine (parallel over shards):
    shards = split(graphs, workers)
    local_minsup = ceil(local_minsup_ratio · minsup · |shard| / |DB|)
    pool.map(_mine_shard, shards) → candidate DFS codes per shard

Phase B — candidate union:
    candidates = ⋃_i shard_codes_i      (dedupe by DFS code tuple)

Phase C — global verify (parallel over candidates):
    pool.imap_unordered(_verify_pattern, candidates)
    each worker rebuilds the projected DB on the full DB and computes
    true global support. keep iff support ≥ minsup.
```

**Correctness sketch.** Downward closure: a globally frequent pattern P has
support ≥ minsup, so by pigeon-hole at least one shard contains
⌈minsup·|shard|/|DB|⌉ supporting graphs. With `local_minsup_ratio = 0.5`
we mine at half that threshold → P is guaranteed in some shard's local
candidate set. Phase C eliminates false positives via global re-verification.

Verification rebuilds the projected DB by bootstrapping from the first
edge of the DFS code and walking the remaining edges via
`enumerate_extensions` — same code path as the production sequential
algorithm. No alternative engine, no semantic drift.

### 2.4 cgSpan parallel (both strategies)

cgSpan's sequential algorithm uses two stateful pruning structures:

- **CGHT** (Canonical Graph Hash Table) — indexes discovered patterns by
  their support set; supports an early-termination check that prunes any
  sub-pattern whose supergraph with identical support has already been
  found.
- **DFS-code trie** — caches early-termination failures along DFS prefixes.

Both are shared across the entire recursion. Parallelizing them naïvely
across workers requires a `Manager()` proxy (or shared `dict`) — practical
experience and prior work both show the lock contention erases any speedup.

**Locked design decision (Validation Session 1).** The parallel variants
**disable both CGHT and the DFS-code trie**. They mine the full *frequent*
pattern set via `gspan_parallel`, then apply a global closedness filter:

> P is closed iff no proper graph-supergraph Q exists in the frequent set
> with `frozenset(Q.gids) == frozenset(P.gids)`.

This matches sequential cgSpan's CGHT semantics exactly. By downward
closure, any supergraph Q of P has Q.gids ⊆ P.gids; equal support forces
gid-set equality, so the filter groups patterns by `frozenset(gids)` and
within each group checks supergraph relationships via `is_subgraph_code`
(the same routine sequential cgSpan uses inside CGHT). The filter is
O(|patterns|² × iso_cost) but iso_cost is tiny for typical DFS codes.

**Honest consequence.** Because parallel cgSpan loses CGHT pruning during
mining, on small / dense databases sequential cgSpan can be *faster* than
the parallel variants — sequential prunes the search tree harder than
4-way parallelism gains. The benchmark CSV documents this.

### 2.5 TKG parallel (both strategies — hybrid)

Sequential TKG's dynamic-minsup threshold prunes aggressively. A naive
"mine at minsup=1 in parallel + top-k filter" loses this pruning entirely
and runs **10–100× slower** than sequential TKG even at workers=1.
Measured on synth_100: sequential TKG 0.012 s vs naive parallel TKG
0.65 s. Unacceptable.

**Hybrid design (corrected).** Parallel variants now:

1. Run sequential `tkg(graphs, k)` to obtain its final dynamic threshold
   τ = min_support of the top-k set. Sequential phase is fast because
   its pruning works.
2. Mine all frequent patterns at `minsup = τ` via `gspan_parallel`. This
   is the heavy phase — parallelized.
3. Apply tie-safe top-k filter on the result.

**Correctness.** Sequential TKG's output is `{p : support(p) ≥ τ}`. By
downward closure, gSpan at minsup=τ exhaustively enumerates the same
set. Top-k filter on this set with `threshold = supports_sorted[k-1]`
matches sequential exactly.

**Amdahl trade-off.** Phase 1 (sequential TKG) is on the critical path.
Overall speedup is bounded by `(T_total - T_seq_tkg) / T_total`. On
large DBs where mining-at-τ dominates total cost, the speedup
approaches gSpan parallel speedup. On small DBs the sequential phase
dominates → parallel will lose to sequential — expected, documented.

A `minsup_floor` parameter overrides the sequential-derived threshold,
useful for the report's "brute-force variant" comparison column.

## 3. Correctness

Single consolidated harness: `src/experiments/verify_parallel_correctness.py`.

```bash
python -m src.experiments.verify_parallel_correctness          # full matrix
python -m src.experiments.verify_parallel_correctness --quick  # subset
```

Tests pattern-set equality vs sequential output for every combination of:

| Axis        | Full matrix                                   |
|-------------|-----------------------------------------------|
| Algorithms  | gSpan, cgSpan, TKG                            |
| Strategies  | task-parallel, data-parallel                  |
| Datasets    | synth_g050 / g100 / g200 / g300               |
| minsup      | 10 %, 15 %, 20 % (gSpan, cgSpan)              |
| k           | 5, 10 (TKG)                                   |
| max_edges   | 3, 5                                          |
| workers     | 2, 4                                          |

Canonical keys:

- **gSpan**: `("V", label)` for 1-vertex; `("E", dfs_code_tuple)` else.
- **cgSpan**: `dfs_code_tuple` (closed patterns are ≥1-edge).
- **TKG**: `("V", label, support)` / `("E", dfs_code_tuple, support)` — support
  in the key catches mis-ranked patterns.

The harness exits 0 iff every pair matches; exit ≥1 lists the diff
(par-only vs seq-only) per failing case for diagnosis.

**Status at implementation freeze:** all suites passed locally during
development (gSpan 48/48, cgSpan 48/48, TKG 12/12). Re-run on the server
before claiming numbers in the report.

## 4. Experimental Setup

### 4.1 Hardware

- Target: 4-core / 8-thread laptop, Windows 11, Python 3.x.
- Server runs (recommended for the report): 16+ logical cores; same Python
  version; Linux `fork` start method will produce a noticeably different
  worker-init cost than Windows `spawn` — document the platform alongside
  the numbers.

### 4.2 Datasets

| Name              | Source                          | Notes                              |
|-------------------|--------------------------------|------------------------------------|
| synth_g050 …300   | `src/synthetic/`                | Tiny, for correctness gating only |
| large_g01000 …    | `src/synthetic/`                | 1 k – 1 M graphs, v=10, e=12       |
| Chemical_340      | SPMF (manual download)          | Real chemistry benchmark           |
| Compound_422      | SPMF (manual download)          | Real chemistry benchmark           |
| NCI-H23           | SPMF (manual download)          | Real chemistry benchmark           |

SPMF datasets must be manually downloaded from
`https://www.philippe-fournier-viger.com/spmf/index.php?link=datasets.php`
into `data/spmf/<name>.txt` before running the benchmark sweep (no
auto-downloader; URL-rot risk avoided).

### 4.3 Benchmark sweep

`src/experiments/run_parallel_benchmarks.py`. Configuration via constants
at the top of the file:

```
DATASETS         = [...]            # synth + auto-detected SPMF files
MINSUP_RATIOS    = [0.15, 0.20]
WORKERS_SWEEP    = [1, 2, 4, 8]
MAX_EDGES        = 3
TKG_K            = 10
RUNS_PER_CONFIG  = 3                # median of 3 (locked Validation S1)
```

Resumable: re-running skips configs already present in
`results/benchmarks/parallel_summary.csv`. Three charts generated under
`results/figures/`:

- `parallel_speedup_<dataset>.png` — speedup vs workers, line per
  algo × strategy.
- `parallel_scalability_<algo>.png` — runtime vs |DB|, three lines
  (seq, task-parallel @ 4 workers, data-parallel @ 4 workers).
- `parallel_strategy_compare.png` — bar chart of best speedup per
  algo × strategy.

**Recommended sweep order on the server:**

1. Run `verify_parallel_correctness.py` (full) → must exit 0.
2. Pre-warm dataset files (load once to populate OS cache).
3. Run `run_parallel_benchmarks.py`; review CSV; scale up
   `WORKERS_SWEEP`, datasets, max_edges as needed.

## 5. Results — Honest Analysis Template

Fill in with server numbers. Key narrative points (write only what the data
supports):

- **gSpan task-parallel** is the cleanest case: independent seed subtrees,
  no shared state. Expect speedup to scale near-linearly to physical cores,
  then taper for hyper-threads.
- **gSpan data-parallel** carries re-verification overhead. Speedup is
  typically lower than task-parallel for the same workers; the gap widens
  with smaller candidate sets (re-verify dominates).
- **cgSpan**: parallel variants may lose to sequential cgSpan on
  small / dense DBs (locked finding; CGHT pruning). On larger DBs where
  mining time dominates pruning savings, parallel variants should win.
- **TKG**: weakest theoretical speedup. The brute-force minsup-floor
  approach mines more candidates than sequential TKG's dynamic-threshold
  approach. Report it as expected, not as a failure of the parallelization.
- **multiprocessing.Pool overhead on Windows** with `spawn` is real: at
  tiny scales (≤ a few hundred graphs, ms-scale sequential time)
  parallel variants are slower than sequential by 1–2 orders of magnitude
  due to spawn + pickling overhead. Cross-over to "parallel wins" happens
  once sequential time exceeds ~1 s. Show this break-even on the
  scalability chart and discuss it honestly.

## 6. Limitations

1. **Single-machine only.** No distributed runtime (Ray / Spark / MPI).
2. **Windows `spawn` overhead.** Cross-platform parity costs absolute
   performance on small DBs.
3. **No work-stealing at deeper granularity.** Heavy 1-edge seeds dominate
   their workers; load imbalance is documented but not mitigated.
4. **Brute-force TKG minsup-floor.** Loses dynamic pruning; correct but
   slow on large DBs.
5. **cgSpan parallel disables CGHT.** Necessary for parallel correctness
   under our chosen runtime; the report should not present this as a
   universally faster cgSpan.

## 7. Reproducibility

```bash
# 1. (Optional) populate data/spmf/ with manually downloaded SPMF files
# 2. Correctness gate
python -m src.experiments.verify_parallel_correctness

# 3. Benchmark sweep (writes CSV + charts; resumable)
python -m src.experiments.run_parallel_benchmarks

# Outputs:
#   results/benchmarks/parallel_summary.csv
#   results/figures/parallel_speedup_<dataset>.png
#   results/figures/parallel_scalability_<algo>.png
#   results/figures/parallel_strategy_compare.png
```

Code freeze: 2026-05-14. See plan
`plans/20260514-1430-parallel-fsm-implementation/plan.md` for full
implementation history including the validation log.
