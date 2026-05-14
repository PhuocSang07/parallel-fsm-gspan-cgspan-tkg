#!/usr/bin/env bash
# run_paper.sh — Full pipeline: generate data → verify → benchmark (paper preset)
#
# Usage:
#   bash run_paper.sh              # full paper preset
#   bash run_paper.sh --quick      # smoke test only (quick preset)
#   bash run_paper.sh --no-verify  # skip correctness gate
#   bash run_paper.sh --algos "gspan cgspan"  # subset of algorithms
#
# Results saved to:
#   results/benchmarks/parallel_summary.csv
#   results/figures/parallel_*.png
#
# Resumable: re-run the same command to continue from where it left off.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SCALE="paper"
SKIP_VERIFY=0
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)      SCALE="quick"; shift ;;
    --no-verify)  SKIP_VERIFY=1; shift ;;
    --algos)      EXTRA_ARGS="--algos $2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "======================================================"
echo " Parallel FSM Benchmark — scale=$SCALE"
echo "======================================================"

# ── Step 1: Generate large datasets ──────────────────────────────────────────
echo ""
echo "[1/3] Generating large synthetic datasets (skips existing)..."
python -m src.experiments.prepare_benchmark_data \
    --sizes 10000 100000 500000 1000000

# ── Step 2: Correctness gate ──────────────────────────────────────────────────
if [[ $SKIP_VERIFY -eq 0 ]]; then
  echo ""
  echo "[2/3] Running correctness verification..."
  python -m src.experiments.verify_parallel_correctness
  echo "  All correctness checks passed."
else
  echo ""
  echo "[2/3] Skipping correctness verification (--no-verify)."
fi

# ── Step 3: Benchmark ─────────────────────────────────────────────────────────
echo ""
echo "[3/3] Running parallel benchmark (scale=$SCALE)..."
echo "  Note: resumable — re-run this script to continue if interrupted."
echo ""
python -m src.experiments.run_parallel_benchmarks \
    --scale "$SCALE" \
    $EXTRA_ARGS

echo ""
echo "======================================================"
echo " Done. Results:"
echo "   CSV   : results/benchmarks/parallel_summary.csv"
echo "   Charts: results/figures/"
echo "======================================================"
