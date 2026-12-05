#!/usr/bin/env bash
# Run twin-check seeds on Antioch and download each run's logs into runs/.
# Usage: bash team/run_batch.sh FIRST_SEED LAST_SEED [VARIANT ...]   (default variants: shadow fixed)
# After each run, team/alloy_sync.sh evaluates it and uploads it to Alloy (needs .env). ALLOY_SYNC=0 to skip.
set -u
first=$1; last=$2; shift 2
variants=${*:-shadow fixed}
mkdir -p runs
for seed in $(seq "$first" "$last"); do
  for v in $variants; do
    case $v in shadow) d=v0_shadow ;; fixed) d=v1_fixed ;; calibrated) d=v2_calibrated ;; *) echo "bad variant $v"; exit 1 ;; esac
    echo "=== seed $seed  variant $v ==="
    out=$(uv run --no-sync antioch scenario run so101_workcell_twin_check --no-stream \
          --set seed="$seed" --set variant="$v" 2>&1)
    echo "$out" | tail -3
    id=$(echo "$out" | grep -oE '[0-9a-f]{32}' | tail -1)
    status=$(echo "$out" | grep -oE 'Passed|Errored|Failed' | tail -1)
    echo "$seed,$v,${id:-none},${status:-unknown}" >> runs/batch_log.csv
    if [ "${status:-}" = "Passed" ] && [ -n "${id:-}" ]; then
      dir="runs/$d/${d}_s$seed"; mkdir -p "$dir"
      for f in config.json chunks.jsonl summary.json; do
        uv run --no-sync antioch scenario download "$id" --artifact "$f" --output "$dir/$f" >/dev/null 2>&1 \
          || echo "  could not download $f for $id"
      done
      # Every finished run is evaluated and sent to Alloy. Set ALLOY_SYNC=0 to skip.
      if [ "${ALLOY_SYNC:-1}" != "0" ]; then bash team/alloy_sync.sh runs || true; fi
    fi
  done
done
echo "done. log: runs/batch_log.csv"
