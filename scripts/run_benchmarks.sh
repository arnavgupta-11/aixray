#!/usr/bin/env bash
# Benchmarks every example RUNS times per backend (default: cpu and cpu-fast)
# into benchmarks/results/<timestamp>/, then checks for regressions against
# benchmarks/baselines/ when baselines exist.
#   RUNS=3 BACKENDS="cpu cpu-fast" scripts/run_benchmarks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
A=${AIXRAY:-./build/release/aixray}
RUNS=${RUNS:-3}
BACKENDS=${BACKENDS:-"cpu cpu-fast"}
OUT=benchmarks/results/$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
for manifest in examples/valid/*.json; do
  name=$(basename "$manifest" .json)
  for backend in $BACKENDS; do
    for i in $(seq 1 "$RUNS"); do
      "$A" benchmark "$manifest" --backend="$backend" --output="$OUT/$name.$backend.$i.json" >/dev/null || true
    done
    baselines=(benchmarks/baselines/$name.$backend.*.json)
    if [ -e "${baselines[0]}" ]; then
      args=()
      for b in "${baselines[@]}"; do args+=("--baseline=$b"); done
      for c in "$OUT/$name.$backend".*.json; do args+=("--current=$c"); done
      echo "== $name on $backend"
      "$A" regression "${args[@]}" || true
    fi
  done
done
echo "results: $OUT  (copy them to benchmarks/baselines/ to make them the new baseline)"
