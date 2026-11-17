#!/usr/bin/env bash
# Runs the five demonstrations from docs/demos.md.
set -uo pipefail
cd "$(dirname "$0")/.."
A=${AIXRAY:-./build/release/aixray}
OUT=${OUT:-out/demo}
mkdir -p "$OUT"
step() { printf '\n\033[1m$ aixray %s\033[0m\n' "$*"; "$A" "$@"; }

echo "### 1. Contract validation"
step validate examples/valid/matmul_relu.json --backend=cpu
step validate examples/invalid/AXR-109_contiguous_with_transposed_strides.json
step validate examples/invalid/AXR-306_matmul_inner_dimension.json
step validate examples/valid/residual_layernorm.json --backend=mock

echo; echo "### 2. Numerical correctness"
step compare examples/valid/mlp_block.json
step compare examples/valid/mlp_block.json --inject=perturb --target=fc2

echo; echo "### 3. Automated edge-case discovery"
step compare examples/valid/matmul_relu.json --inject=remainder-bug
step fuzz examples/valid/matmul_relu.json --inject=remainder-bug --cases=200 --seed=42 --save-dir="$OUT/fuzz"
step compare "$OUT/fuzz/minimized.json" --inject=remainder-bug

echo; echo "### 4. Performance regression"
for i in 1 2 3; do
  "$A" benchmark examples/valid/mlp_block.json --backend=cpu-fast --iterations=50 --output="$OUT/fast$i.json" >/dev/null
  "$A" benchmark examples/valid/mlp_block.json --backend=cpu --iterations=50 --output="$OUT/ref$i.json" >/dev/null
done
step regression --baseline="$OUT/fast1.json" --baseline="$OUT/fast2.json" --baseline="$OUT/fast3.json" \
  --current="$OUT/ref1.json" --current="$OUT/ref2.json" --current="$OUT/ref3.json" --output="$OUT/regression.json"
step report "$OUT/regression.json" --output="$OUT/regression.md"

echo; echo "### 5. Backend portability"
step compare examples/valid/matmul_relu.json --candidate=mock
PLUGIN=$(dirname "$A")/aixray_example_plugin.so
if [ -f "$PLUGIN" ]; then
  step compare examples/valid/matmul_relu.json --candidate=example --plugin="$PLUGIN"
fi
echo; echo "outputs in $OUT"
