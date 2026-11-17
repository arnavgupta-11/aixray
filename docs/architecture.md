# Architecture

AIXRay is a C++20 core library (`aixray_core`), a command-line front end
(`aixray`), and Python tooling: a local web app, an independent NumPy
reference, and a port of the input generator.

## Pipeline

```text
  manifest.json
       │
  JSON reader ─────────── src/core/json.cpp            positions, exact integers, duplicate keys
       │
  manifest parser ─────── src/parser/                   AXR-0xx..2xx; structure, then graph
       │
  contract validator ──── src/validator/                AXR-3xx; backend-independent operand rules
       │
  capability check ────── src/backend/backend.cpp       AXR-4xx; what a backend says it supports
       │
  input generator ─────── src/core/random.cpp           xoshiro256**, one stream per tensor
       │
  backends ────────────── src/backend/{cpu,mock}/       cpu, cpu-fast, mock; plugins via dlopen
       │
  execution engine ────── src/executor/                 allocate, fill, execute, output health
       │
       ├── comparator + attribution ── src/comparison/  AXR-5xx
       ├── fuzzer + minimizer ──────── src/fuzzing/
       └── benchmark + regression ──── src/profiling/   AXR-6xx
       │
  reports ─────────────── src/reporting/                aixray.*.v1 JSON, Markdown
       │
  CLI (src/cli/) ── web app (python/aixray/ui/)
```

## Modules

| Module | Files | Responsibility |
|---|---|---|
| JSON reader | `json.hpp`, `src/core/json.cpp` | Strict RFC 8259 parser; every value keeps line/column; integers keep their lexeme; depth limit 128 |
| Tensor model | `tensor.hpp`, `src/core/tensor.cpp` | dtypes, layouts, element-based strides, overflow-checked sizes, row-major and overlap checks, input initializers |
| Operation model | `operation.hpp`, `src/core/operation.cpp` | six operation types, arity, attributes |
| Graph | `graph.hpp`, `src/core/graph.cpp` | deterministic topological order, cycle detection, inputs/outputs |
| Manifest parser / writer | `manifest.hpp`, `manifest_writer.hpp`, `src/parser/` | schema 1.0 rules; serialization and workload fingerprints |
| Diagnostics | `diagnostics.hpp`, `src/diagnostics/` | 69 stable codes, severities, JSON Pointer + line/column, expected/received/hint |
| Contracts | `contract.hpp`, `src/validator/` | broadcasting, matmul shapes, normalization parameters, dtype rules, output aliasing |
| Host tensors | `host_tensor.hpp`, `src/core/host_tensor.cpp` | 64-byte-aligned storage sized for the strides; logical value access |
| Random inputs | `random.hpp`, `src/core/random.cpp` | platform-independent generator; uniform, normal, constant |
| Backend API | `backend.hpp`, `plugin.hpp`, `src/backend/backend.cpp`, `plugin_loader.cpp` | `Backend`, capabilities, options, registry, capability checks, plugin ABI |
| CPU backends | `cpu_kernels.hpp`, `src/backend/cpu/` | `cpu` reference kernels (double accumulation); `cpu-fast` candidate |
| Mock backend | `src/backend/mock/` | reference kernels + injected faults |
| Execution engine | `execution.hpp`, `src/executor/` | validation → allocation → inputs → execute → NaN/Inf check; stats and checksums |
| Comparison | `comparison.hpp`, `src/comparison/` | tolerance rule, per-tensor errors, attribution (facts, hypotheses), repeated runs, run files |
| Fuzzing | `fuzzing.hpp`, `src/fuzzing/` | deterministic shape/value mutation, classification, minimization |
| Benchmarking | `benchmark.hpp`, `src/profiling/` | cold start/execution/end-to-end timing, memory, statistics, regression verdicts |
| Reports | `run_report.hpp`, `report.hpp`, `src/reporting/` | JSON documents and Markdown rendering |
| Environment | `environment.hpp`, `src/core/environment.cpp` | compiler, build type, OS, CPU, threads |
| CLI | `src/cli/main.cpp` | eight commands |
| Python | `python/aixray/` | web app (`ui/`), NumPy reference, generator port |

## Result documents

| Format | Written by | Contents |
|---|---|---|
| `aixray.validate.v1` | `validate --format=json` | validity, diagnostics, workload summary |
| `aixray.run.v1` | `run --output` / `--format=json` | backend, environment, timing, diagnostics, per-tensor stats and values |
| `aixray.compare.v1` | `compare` | tolerance, per-tensor errors, attribution, diagnostics, reproduce |
| `aixray.fuzz.v1` | `fuzz` | options, counts, invalid codes, failures, minimized manifest |
| `aixray.benchmark.v1` | `benchmark` | statistics, samples, memory, environment, fingerprint |
| `aixray.regression.v1` | `regression` | medians, change, noise method, verdict, conditions, recommendations |
| `aixray.backends.v1` | `backends --format=json` | capabilities |

## Design rules

- **Validate before executing.** A backend never sees a workload that failed
  manifest, contract or capability checks.
- **Facts, not guesses.** Diagnostics state what was expected and found.
  Attribution reports where a divergence starts as a fact; causes are listed
  separately as unverified hypotheses, and "unknown" is a valid answer.
- **Deterministic and reproducible.** Same manifest, same seed → same inputs,
  same diagnostics, same execution order, same checksums. Every result carries
  the command that reproduces it.
- **Conservative about performance.** No regression verdict without evidence
  that the change exceeds run-to-run noise.
- **No hidden dependencies.** The core uses only the C++ standard library
  (plus `dl` for plugins). GoogleTest, NumPy and pytest are test-only.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | A problem was found (or a warning with `--strict`) |
| 2 | Usage error, or an output file could not be written |
