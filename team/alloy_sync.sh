#!/usr/bin/env bash
# Evaluate every run under RUNS_DIR and upload the new ones to Alloy.
# Safe to re-run: runs already uploaded are skipped (alloy_mcap/uploaded.txt).
# Needs Alloy credentials in .env. Called automatically by team/run_batch.sh after each run.
# Usage: bash team/alloy_sync.sh [RUNS_DIR]   (default runs)
set -u
root=${1:-runs}
eval_dir="$root/_evaluation"
if ! uv run --no-sync python evaluate_batch.py --input "$root" --output "$eval_dir" >/dev/null 2>&1; then
  echo "  alloy_sync: evaluation failed, uploading without verdicts"
fi
uv run --no-sync python -m team.eval.to_alloy "$root" --eval "$eval_dir" --upload 2>&1 | tail -3 \
  || echo "  alloy_sync: upload step failed, will retry on next sync"
