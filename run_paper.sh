#!/usr/bin/env bash
# run_paper.sh — Full pipeline: generate data → benchmark (paper preset)
#
# Usage:
#   bash run_paper.sh                          # full paper preset
#   bash run_paper.sh --quick                  # smoke test (quick preset)
#   bash run_paper.sh --scale full             # any preset name
#   bash run_paper.sh --verify                 # run correctness gate before bench
#   bash run_paper.sh --algos "gspan cgspan"   # subset of algorithms
#   bash run_paper.sh --sizes "10000 100000"   # override synthetic sizes to generate
#
# Verification is OFF by default — already validated during development.
# Re-enable with --verify if you want a fresh sanity check.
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
RUN_VERIFY=0
SIZES="10000 100000 500000 1000000"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)    SCALE="quick"; shift ;;
    --scale)    SCALE="$2"; shift 2 ;;
    --verify)   RUN_VERIFY=1; shift ;;
    --algos)    EXTRA_ARGS="--algos $2"; shift 2 ;;
    --sizes)    SIZES="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "======================================================"
echo " Parallel FSM Benchmark — scale=$SCALE"
echo "======================================================"

# ── Step 1: Generate large datasets ──────────────────────────────────────────
echo ""
echo "[1/2] Generating large synthetic datasets (skips existing): $SIZES"
python -m src.experiments.prepare_benchmark_data --sizes $SIZES

# ── (Optional) Correctness gate ──────────────────────────────────────────────
if [[ $RUN_VERIFY -eq 1 ]]; then
  echo ""
  echo "[optional] Running correctness verification (--verify)..."
  python -m src.experiments.verify_parallel_correctness
  echo "  All correctness checks passed."
fi

# ── Step 2: Benchmark ─────────────────────────────────────────────────────────
echo ""
echo "[2/2] Running parallel benchmark (scale=$SCALE)..."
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
