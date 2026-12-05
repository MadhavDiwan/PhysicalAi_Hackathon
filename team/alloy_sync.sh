#!/usr/bin/env bash
# Evaluate every run under RUNS_DIR and upload it to Alloy with Apurva's pipeline.
#   evaluate_batch.py  -> per-run verdict + alloy_input.json
#   alloy_batch.py     -> MCAP + upload + investigation prompt (skips runs already uploaded)
# Needs Alloy credentials in .env. Called by team/run_batch.sh after each run (ALLOY_SYNC=0 to skip).
# Usage: bash team/alloy_sync.sh [RUNS_DIR]   (default runs)
set -u
root=${1:-runs}
eval_dir="$root/_evaluation"
alloy_dir="$root/_alloy"
if ! uv run --no-sync python evaluate_batch.py --input "$root" --output "$eval_dir" >/dev/null 2>&1; then
  echo "  alloy_sync: evaluation failed"; exit 0
fi
uv run --no-sync python alloy_batch.py batch --input "$eval_dir" --output "$alloy_dir" --upload 2>&1 | tail -4 \
  || echo "  alloy_sync: upload failed, will retry on next sync"
