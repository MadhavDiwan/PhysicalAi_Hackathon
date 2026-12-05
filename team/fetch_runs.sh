#!/usr/bin/env bash
# Download twin-check logs for many runs at once and sort them into runs/<variant>/<variant>_s<seed>/.
# Seed and variant are read from each run's config.json, so you only need the run IDs.
# Usage: bash team/fetch_runs.sh ids.txt        (one run ID per line, anything else on the line is ignored)
#        bash team/fetch_runs.sh ID1 ID2 ...
set -u
if [ $# -eq 1 ] && [ -f "$1" ]; then ids=$(grep -oE '[0-9a-f]{32}' "$1"); else ids=$(printf '%s\n' "$@" | grep -oE '[0-9a-f]{32}'); fi
tmp=runs/.incoming; mkdir -p "$tmp"
ok=0; bad=0
for id in $ids; do
  if ! uv run --no-sync antioch scenario download "$id" --artifact config.json --output "$tmp/$id.json" >/dev/null 2>&1; then
    echo "skip $id: no config.json (failed run or not a twin-check run)"; bad=$((bad+1)); continue
  fi
  where=$(uv run --no-sync python -c "import json,sys;c=json.load(open(sys.argv[1]));print(c['variant'],c['seed'])" "$tmp/$id.json") || { echo "skip $id: unreadable config"; bad=$((bad+1)); continue; }
  set -- $where; v=$1; seed=$2
  dir="runs/$v/${v}_s$seed"; mkdir -p "$dir"
  mv "$tmp/$id.json" "$dir/config.json"
  for f in chunks.jsonl summary.json; do
    uv run --no-sync antioch scenario download "$id" --artifact "$f" --output "$dir/$f" >/dev/null 2>&1 || echo "  $id: could not download $f"
  done
  echo "$id -> $dir"; ok=$((ok+1))
done
echo "done: $ok fetched, $bad skipped"
