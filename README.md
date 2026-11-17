# AIXRay

**Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis in C++ and Python.**

> Understand why your AI workload fails, produces incorrect results, or performs worse than expected.

[![ci](https://github.com/OWNER/aixray/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/aixray/actions/workflows/ci.yml)
[![sanitizers](https://github.com/OWNER/aixray/actions/workflows/sanitizer.yml/badge.svg)](https://github.com/OWNER/aixray/actions/workflows/sanitizer.yml)

> **Status: pre-alpha (v0.0.1).** Workload manifests can be parsed and
> validated. Execution, differential testing, fuzzing and benchmarking are not
> implemented yet. See [what works today](#what-works-today) and the
> [roadmap](docs/roadmap.md).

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
| 33 stable diagnostic codes with line/column, JSON Pointer, expected/received and hints | ✅ |
| `aixray validate` with text and JSON output | ✅ |
| Operation contracts (shape/dtype compatibility) | Milestone 2 |
| CPU reference backend, `aixray run` | Milestone 2 |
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
aixray validate examples/valid/matmul_relu.json
aixray validate my_workload.json --format=json   # machine-readable
aixray validate my_workload.json --strict        # warnings fail too (for CI)
```

A valid manifest:

```text
$ aixray validate examples/valid/residual_layernorm.json
examples/valid/residual_layernorm.json: valid (2 operations, 6 tensors, 0 warnings)
  workload: residual_layernorm (schema 1.0, seed 2026)
  inputs:   X [16, 32] f32 strides=[1, 16], R [16, 32] f32, gamma [32] f32, beta [32] f32
  outputs:  Y [16, 32] f32
  order:    1. residual: add(X, R) -> S
            2. norm: layernorm(S, gamma, beta; axis=-1, epsilon=1e-05) -> Y
  checks:   atol=1e-05 rtol=1e-04
  note:     operation shape/dtype contracts are not checked yet (Milestone 2)
```

An invalid one:

```text
$ aixray validate examples/invalid/AXR-109_contiguous_with_transposed_strides.json
examples/invalid/AXR-109_contiguous_with_transposed_strides.json:14:18: error AXR-109: Tensor 'A' is declared contiguous but its strides are not row-major
  at:       /tensors/0/strides
  expected: strides [8, 1] (row-major)
  received: strides [1, 4]
  hint:     use "layout": "strided" for non-contiguous views, or remove "strides"

examples/invalid/AXR-109_contiguous_with_transposed_strides.json: invalid (1 error, 0 warnings)
```

Exit codes: `0` valid, `1` invalid, `2` usage error.

- Manifest format: [docs/workload-schema.md](docs/workload-schema.md)
- Every diagnostic code: [docs/diagnostic-codes.md](docs/diagnostic-codes.md)
- Examples: [examples/valid](examples/valid) and [examples/invalid](examples/invalid) (named after the code they trigger)

## Tests

```bash
ctest --preset dev
```

- **Unit tests** (GoogleTest): JSON reader, tensor math, graph ordering,
  every manifest rule, diagnostic rendering, and a check that every code is
  documented.
- **CLI tests**: every file in `examples/valid` must pass; every file in
  `examples/invalid` must fail with the code in its name.
- **CI**: GCC and Clang in Debug and Release with warnings as errors, plus an
  ASan/UBSan job.

## Known limitations

- Validation is structural. Operand compatibility (for example `matmul`
  inner dimensions) is not checked until Milestone 2.
- Nothing executes yet: there is no backend.
- Schema 1.0 excludes scalars, zero-sized dimensions, broadcast/negative
  strides and in-place operations; see
  [design decision 0002](docs/design-decisions/0002-schema-1.0-scope.md).
- Linux only for now; the code uses GCC/Clang overflow builtins.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
