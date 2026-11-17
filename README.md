# AIXRay

**Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis in C++ and Python.**

> Understand why your AI workload fails, produces incorrect results, or performs worse than expected.

[![ci](https://github.com/OWNER/aixray/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/aixray/actions/workflows/ci.yml)
[![sanitizers](https://github.com/OWNER/aixray/actions/workflows/sanitizer.yml/badge.svg)](https://github.com/OWNER/aixray/actions/workflows/sanitizer.yml)

> **Status: pre-alpha (v0.0.2), Milestones 0–2 complete.** Workloads can be
> validated (schema, graph, operation contracts, backend capabilities) and
> executed on the CPU reference backend with seeded, reproducible inputs.
> Differential testing, fuzzing and benchmarking are next. See
> [what works today](#what-works-today) and the [roadmap](docs/roadmap.md).

## The problem

An AI workload passes through many layers before it runs: tensor
representations, computation graphs, compilers, runtimes, memory allocators,
execution backends and drivers. It can fail or slow down at any of them. A
tensor has a layout a kernel does not support. A kernel is numerically wrong
for one odd shape. An optimization speeds up one kernel but slows the whole
application. Each layer has its own debugging tools, and reproducing a
failure usually means building a test case by hand.

AIXRay aims to be one validation and diagnostic layer across those
components: describe a workload once, validate its requirements, run it on
different backends, compare the results, generate edge cases, measure
performance, and produce an evidence-based, reproducible report.

## Objectives (v0.1)

1. A standard, versioned representation for AI computation workloads.
2. Validation of tensor and kernel requirements before execution.
3. A CPU reference backend.
4. Comparison of reference and candidate outputs with configurable tolerances.
5. Generated inputs and edge cases with deterministic seeds.
6. Reproducible numerical failures.
7. Recorded execution configuration and performance measurements.
8. Detection of possible performance regressions.
9. Structured diagnostic reports (JSON and Markdown).
10. A backend interface that new backends can implement without redesign.

## Architecture

```text
Workload manifest -> JSON reader -> Manifest parser -> Contract validator -> Test generator
                                                                                  |
                         Report <- Diagnostics <- Regression <- Comparator <- Backend API
                                                                              (CPU / mock / GPU)
```

Details, including which modules exist today: [docs/architecture.md](docs/architecture.md).

## What works today

| Feature | Status |
|---|---|
| Versioned JSON workload manifest (schema 1.0) | ✅ |
| Tensor model: 8 dtypes, contiguous and strided layouts, overflow-safe sizes, overlap detection | ✅ |
| Operation model: `add`, `multiply`, `matmul`, `relu`, `softmax`, `layernorm` | ✅ |
| Graph checks: references, single producer, cycles, deterministic execution order | ✅ |
| Operation contracts: dtypes, NumPy broadcasting, matmul shapes, layernorm parameters, output aliasing | ✅ |
| Backend API with capability checks; CPU reference backend (f32/f64, any strided layout) | ✅ |
| Seeded, platform-independent input generation (uniform, normal, constant) | ✅ |
| `aixray run`: per-tensor stats, checksums, NaN/Inf detection, JSON results with environment metadata | ✅ |
| 52 stable diagnostic codes with line/column, JSON Pointer, expected/received and hints | ✅ |
| CPU kernels cross-checked against NumPy (≤ 4 ulp per operation) | ✅ |
| Differential testing, `aixray compare` | Milestone 3 |
| Property-based fuzzing and minimization | Milestone 4 |
| Benchmarking and regression detection | Milestone 5 |
| Mock and GPU backends | Milestones 3 and 6 |

## Build

Requirements: Linux, CMake ≥ 3.21, Ninja, GCC ≥ 12 or Clang ≥ 16. The core
library has no third-party dependencies; GoogleTest is downloaded for the
tests if it is not installed.

```bash
git clone https://github.com/OWNER/aixray.git
cd aixray
cmake --preset release
cmake --build --preset release
ctest --preset release
```

The binary is `build/release/aixray`. Other presets: `dev` (Debug, warnings
as errors) and `asan` (AddressSanitizer + UndefinedBehaviorSanitizer).

## Usage

```bash
aixray validate examples/valid/matmul_relu.json                  # schema, graph, contracts
aixray validate my_workload.json --backend=cpu --strict          # + backend support; warnings fail
aixray run examples/valid/mlp_block.json                         # execute on the CPU backend
aixray run my_workload.json --output=results/run.json            # full results incl. every value
aixray run my_workload.json --format=json                        # machine-readable summary
aixray backends                                                  # what each backend supports
```

Running a workload:

```text
$ aixray run examples/valid/residual_layernorm.json
examples/valid/residual_layernorm.json: ok on backend 'cpu' (reference)
  workload:  residual_layernorm (seed 2026)
  inputs:
    X      [16, 32] f32  uniform(-1, 1)  min -0.995273    max 0.998036     mean 0.0208379    checksum c7f29bc752346627
    R      [16, 32] f32  uniform(-1, 1)  min -0.999054    max 0.998146     mean 0.0139573    checksum d50d720cf0ec3272
    gamma  [32] f32      normal(1, 0.1)  min 0.815291     max 1.14981      mean 1.01315      checksum 55d0d21164bdc197
    beta   [32] f32      constant(0)     min 0            max 0            mean 0            checksum 8421ae126c7ced25
  intermediates:
    S      [16, 32] f32                  min -1.87909     max 1.88581      mean 0.0347952    checksum 9b6c3ebd827be661
  outputs:
    Y      [16, 32] f32                  min -2.4737      max 2.4422       mean 0.00150237   checksum a13b2d259f32a86b
  timing:    inputs 0.130747 ms, execution 0.073826 ms (single run, not a benchmark)
  reproduce: aixray run examples/valid/residual_layernorm.json --backend=cpu
```

The same manifest and seed always give the same checksums. `X` is stored
column-major (`"strides": [1, 16]`) but gets the same values it would have
contiguously, so layouts can be compared directly.

An operation contract violation:

```text
$ aixray validate examples/invalid/AXR-306_matmul_inner_dimension.json
examples/invalid/AXR-306_matmul_inner_dimension.json:32:5: error AXR-306: Inner dimensions of 'matmul' operation 'op1' differ: 8 vs 6
  at:       /operations/0
  expected: [M, K] x [K, N]
  received: A [4, 8] f32, B [6, 8] f32
```

A layout mistake caught while parsing:

```text
$ aixray validate examples/invalid/AXR-109_contiguous_with_transposed_strides.json
examples/invalid/AXR-109_contiguous_with_transposed_strides.json:14:18: error AXR-109: Tensor 'A' is declared contiguous but its strides are not row-major
  at:       /tensors/0/strides
  expected: strides [8, 1] (row-major)
  received: strides [1, 4]
  hint:     use "layout": "strided" for non-contiguous views, or remove "strides"

examples/invalid/AXR-109_contiguous_with_transposed_strides.json: invalid (1 error, 0 warnings)
```

Exit codes: `0` success, `1` invalid workload or failed run, `2` usage error.

- Manifest format: [docs/workload-schema.md](docs/workload-schema.md)
- Every diagnostic code: [docs/diagnostic-codes.md](docs/diagnostic-codes.md)
- Writing a backend: [docs/backend-api.md](docs/backend-api.md)
- Examples: [examples/valid](examples/valid) and [examples/invalid](examples/invalid) (named after the code they trigger)

## Tests

```bash
ctest --preset dev
```

- **Unit tests** (GoogleTest, 95 tests): JSON reader, tensor math, graph
  ordering, every manifest and contract rule, kernels, input generator golden
  values, capability checks, the execution engine, and a check that every
  diagnostic code is documented.
- **CLI tests**: every file in `examples/valid` must validate and run; every
  file in `examples/invalid` must fail with the code in its name.
- **NumPy cross-check** (pytest): each operation's recorded output is
  recomputed from its recorded inputs with NumPy and must agree within 4 ulp;
  inputs must match a pure-Python port of the generator bit for bit; runs
  must be reproducible and layout-independent. Needs `pip install numpy pytest`.
- **CI**: GCC and Clang in Debug and Release with warnings as errors, plus an
  ASan/UBSan job.

## Known limitations

- One backend: the CPU reference, which is single-threaded and written for
  accuracy, not speed. Timings from `aixray run` are single runs, not
  benchmarks.
- No differential comparison yet (`aixray compare`, Milestone 3).
- Integer dtypes pass validation but no backend executes them yet.
- Schema 1.0 excludes scalars, zero-sized dimensions, broadcast/negative
  strides and in-place operations; see
  [design decision 0002](docs/design-decisions/0002-schema-1.0-scope.md).
- Linux only for now; the code uses GCC/Clang overflow builtins.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
