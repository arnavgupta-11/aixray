# Demonstrations

Five demonstrations, each runnable from the repository root after
`cmake --preset release && cmake --build --preset release`. `scripts/demo.sh`
runs all five. Each also works in the web app.

```bash
A=./build/release/aixray
```

## 1. Contract validation

A valid workload passes; a layout mistake and a shape mistake fail with
specific explanations.

```bash
$A validate examples/valid/matmul_relu.json --backend=cpu
$A validate examples/invalid/AXR-109_contiguous_with_transposed_strides.json
$A validate examples/invalid/AXR-306_matmul_inner_dimension.json
$A validate examples/valid/residual_layernorm.json --backend=mock    # strided input: AXR-404
```

Expected: `valid`; `AXR-109` (strides `[1, 4]` are not row-major `[8, 1]`);
`AXR-306` (`A [4, 8] × B [6, 8]`); `AXR-404` (the mock backend requires
contiguous memory, with expected and received strides).

## 2. Numerical correctness

A candidate produces a wrong value; AIXRay detects it and names the operation.

```bash
$A compare examples/valid/mlp_block.json                                  # cpu-fast: PASS
$A compare examples/valid/mlp_block.json --inject=perturb --target=fc2    # FAIL at fc2
$A compare examples/valid/mlp_block.json --inject=nan --target=act1       # AXR-502 at act1
```

Expected: the second command reports `AXR-501` for `logits` and `probs` and
`AXR-506` *Divergence starts at operation 'fc2'*, with facts (fc2's inputs
match) and hypotheses (a single wrong element points to an indexing error).

## 3. Automated edge-case discovery

The fuzzer finds a failure that depends on a particular shape and saves a
minimal, replayable case.

```bash
$A compare examples/valid/matmul_relu.json --inject=remainder-bug           # PASS: K = 8
$A fuzz examples/valid/matmul_relu.json --inject=remainder-bug --cases=200 --seed=42 --save-dir=out/fuzz
$A compare out/fuzz/minimized.json --inject=remainder-bug                   # FAIL on a 1×1 matmul
```

And a real bug in the `cpu-fast` candidate, found the same way:

```bash
$A fuzz examples/valid/residual_layernorm.json --cases=300 --seed=1
$A compare tests/regression/layernorm_large_mean.json                       # one-pass variance
```

## 4. Performance regression

Two measured implementations and a generated comparison report.

```bash
for i in 1 2 3; do
  $A benchmark examples/valid/mlp_block.json --backend=cpu-fast --output=out/fast$i.json
  $A benchmark examples/valid/mlp_block.json --backend=cpu      --output=out/ref$i.json
done
$A regression --baseline=out/fast1.json --baseline=out/fast2.json --baseline=out/fast3.json \
              --current=out/ref1.json --current=out/ref2.json --current=out/ref3.json --output=out/regression.json
$A report out/regression.json --output=out/regression.md
```

Expected: `REGRESSION` (the reference kernels are several times slower), with
`AXR-603` noting that the backend differs. With a single file per side the
same comparison reports `POSSIBLE REGRESSION`; see
[benchmarking.md](benchmarking.md).

## 5. Backend portability

The same workload through the CPU reference, the CPU candidate, the mock
backend and a plugin.

```bash
$A run examples/valid/matmul_relu.json --backend=cpu
$A compare examples/valid/matmul_relu.json --candidate=cpu-fast
$A compare examples/valid/matmul_relu.json --candidate=mock
$A backends --plugin=build/release/aixray_example_plugin.so
$A compare examples/valid/matmul_relu.json --candidate=example --plugin=build/release/aixray_example_plugin.so
```

The mock backend is a test backend: it runs the reference kernels and is not
evidence of compatibility with any real device. The example plugin is a
separate shared library implementing matmul, add and relu with plain loops;
it passes the comparison within the manifest's tolerance.
