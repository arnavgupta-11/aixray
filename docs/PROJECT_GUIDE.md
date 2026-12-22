# AIXRay — Complete Project Guide

Everything about AIXRay in one document, assembled from the files in `docs/` (regenerate with `scripts/build_guide.py`).

## Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Workload manifest schema](#workload-manifest-schema)
4. [Command-line reference](#command-line-reference)
5. [The web app](#the-web-app)
6. [Backends and plugins](#backends-and-plugins)
7. [Diagnostic codes](#diagnostic-codes)
8. [Benchmarking and regression detection](#benchmarking-and-regression-detection)
9. [Testing](#testing)
10. [Demonstrations](#demonstrations)
11. [Roadmap](#roadmap)
12. [Design decisions](#design-decisions)

## Overview

**Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis in C++ and Python.**

> Understand why your AI workload fails, produces incorrect results, or performs worse than expected.

[![ci](https://github.com/arnavgupta-11/aixray/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavgupta-11/aixray/actions/workflows/ci.yml)
[![sanitizers](https://github.com/arnavgupta-11/aixray/actions/workflows/sanitizer.yml/badge.svg)](https://github.com/arnavgupta-11/aixray/actions/workflows/sanitizer.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)

AIXRay takes a small, versioned description of an AI computation graph and:

1. **validates** it before anything runs: schema, graph structure, operation contracts, backend capabilities;
2. **executes** it on a backend with inputs generated deterministically from a seed;
3. **compares** a candidate backend against a trusted CPU reference, tensor by tensor, and names the **first operation where results diverge**;
4. **fuzzes** it: generates shape and value variants, finds failures, and **shrinks them to minimal reproducers**;
5. **benchmarks** it with warm-ups and repeated runs, and flags **regressions only when they exceed the measurement noise**;
6. **reports** every result as JSON and Markdown that separate facts from hypotheses and include the exact command to reproduce.

All of it is available from a CLI and from a **local web app**.

![AIXRay web app: a failed differential test, localized to one operation](images/web-app-compare.png)

## Architecture

AIXRay is a C++20 core library (`aixray_core`), a command-line front end
(`aixray`), and Python tooling: a local web app, an independent NumPy
reference, and a port of the input generator.

### Pipeline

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

### Modules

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

### Result documents

| Format | Written by | Contents |
|---|---|---|
| `aixray.validate.v1` | `validate --format=json` | validity, diagnostics, workload summary |
| `aixray.run.v1` | `run --output` / `--format=json` | backend, environment, timing, diagnostics, per-tensor stats and values |
| `aixray.compare.v1` | `compare` | tolerance, per-tensor errors, attribution, diagnostics, reproduce |
| `aixray.fuzz.v1` | `fuzz` | options, counts, invalid codes, failures, minimized manifest |
| `aixray.benchmark.v1` | `benchmark` | statistics, samples, memory, environment, fingerprint |
| `aixray.regression.v1` | `regression` | medians, change, noise method, verdict, conditions, recommendations |
| `aixray.backends.v1` | `backends --format=json` | capabilities |

### Design rules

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

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | A problem was found (or a warning with `--strict`) |
| 2 | Usage error, or an output file could not be written |

## Workload manifest schema

A workload manifest is a strict JSON document (RFC 8259: no comments, no
trailing commas) that describes a small computation graph: the tensors it
uses, the operations that connect them, and how results should be checked.

`aixray validate <manifest.json>` checks a manifest against this document.
`aixray run <manifest.json>` executes it. Every rule below maps to a
diagnostic code in
[diagnostic-codes.md](diagnostic-codes.md).

### Example

```json
{
  "schema_version": "1.0",
  "name": "matmul_relu_example",
  "seed": 42,
  "tensors": [
    { "id": "A", "shape": [4, 8], "dtype": "f32" },
    { "id": "B", "shape": [8, 6], "dtype": "f32" },
    { "id": "C", "shape": [4, 6], "dtype": "f32" },
    { "id": "D", "shape": [4, 6], "dtype": "f32" }
  ],
  "operations": [
    { "id": "op1", "type": "matmul", "inputs": ["A", "B"], "outputs": ["C"] },
    { "id": "op2", "type": "relu",   "inputs": ["C"],      "outputs": ["D"] }
  ],
  "checks": { "atol": 0.00001, "rtol": 0.0001 }
}
```

More examples: [`examples/valid/`](../examples/valid). Every file in
[`examples/invalid/`](../examples/invalid) is named after the diagnostic it
triggers.

### Top-level fields

| Field | Type | Required | Default | Rules |
|---|---|---|---|---|
| `schema_version` | string | yes | — | Must be `"1.0"`. Checked first; nothing else is read if it is wrong (`AXR-006`). |
| `name` | string | yes | — | Identifier (see below). Used in reports and file names. |
| `description` | string | no | `""` | Free text. |
| `seed` | integer | yes | — | 0 to 2^64−1. Seeds all random input generation so runs are reproducible. Required on purpose: a workload without a recorded seed cannot be replayed. |
| `tensors` | array | yes | — | At least one [tensor](#tensors). |
| `operations` | array | yes | — | At least one [operation](#operations). |
| `outputs` | array of strings | no | inferred | Tensor ids whose values are the workload's results. If omitted, every tensor that is written but never read is an output. Each entry must be written by some operation (`AXR-212`). |
| `checks` | object | no | see below | Numerical comparison tolerances. |
| `requirements` | object | no | none | Execution requirements. |

Unknown fields produce warning `AXR-007` and are ignored. Duplicate keys in
any object are an error (`AXR-008`).

**Identifiers** (workload `name`, tensor and operation `id`, backend names)
match `[A-Za-z_][A-Za-z0-9_.-]{0,127}`: a letter or underscore, then letters,
digits, `_`, `.` or `-`, at most 128 characters in total.

### Tensors

| Field | Type | Required | Default | Rules |
|---|---|---|---|---|
| `id` | string | yes | — | Identifier, unique among tensors. |
| `shape` | array of integers | yes | — | Rank 1 to 8; every dimension ≥ 1. |
| `dtype` | string | yes | — | One of `f16`, `bf16`, `f32`, `f64`, `i8`, `i32`, `i64`, `bool`. |
| `layout` | string | no | `"contiguous"` | `"contiguous"` or `"strided"`. |
| `strides` | array of integers | see rules | row-major | Measured in **elements**, not bytes. One per dimension, each ≥ 1. |
| `init` | object | no | uniform [−1, 1) | How a graph input is filled. See [Input values](#input-values). |

Layout and strides:

- `"contiguous"` means row-major (C order). `strides` may be omitted; if
  given, it must equal the row-major strides (`AXR-109`). Strides of size-1
  dimensions are ignored in this comparison because they never affect
  addressing.
- `"strided"` requires explicit `strides` (`AXR-109`). Use it for transposed
  views (`shape [8, 4]`, `strides [1, 8]`), padded rows (`shape [4, 8]`,
  `strides [10, 1]`) and similar.
- If strides could make two indices address the same element, AIXRay warns
  (`AXR-111`). Overlapping views are only safe as read-only inputs.
- Element count, byte size and the storage reachable through the strides
  must fit in a signed 64-bit integer (`AXR-110`).

The parser accepts every dtype listed above. Whether a backend can execute a
given dtype is a backend capability (`AXR-403`). The CPU reference backend
supports `f32` and `f64`; `aixray backends` lists what each backend supports.

#### Input values

Tensors that are read but never written are the workload's inputs. Their
values are generated from the workload `seed` when it runs:

| `init` | Parameters | Values |
|---|---|---|
| `{"distribution": "uniform", "low": -1, "high": 1}` | `low < high` | Uniform in `[low, high)`. The default. |
| `{"distribution": "normal", "mean": 0, "std": 1}` | `std > 0` | Normal, via Box-Muller. |
| `{"distribution": "constant", "value": 0.5}` | | Every element equals `value`. |

Missing parameters take the defaults shown. Generation is deterministic and
platform-independent:

- Each tensor has its own random stream derived from the workload `seed` and
  the tensor `id` (xoshiro256** seeded through SplitMix64), so adding,
  removing or reordering other tensors does not change its values.
- Values are generated in **logical row-major order** and then stored through
  the tensor's strides. The same tensor gets the same values whatever its
  layout, which makes layouts directly comparable.
- Values are computed in double precision and rounded to the tensor's dtype.
  Uniform and constant values are bit-identical on every platform. Normal
  values use the C library's `log`, `sqrt` and `cos` and may differ in the
  last bit between C libraries.

`python/aixray/rng.py` is an independent Python implementation of the same
generator, and the test suite checks that both produce identical values.

`init` on a tensor that an operation writes is ignored with warning `AXR-113`.

### Operations

| Field | Type | Required | Rules |
|---|---|---|---|
| `id` | string | yes | Identifier, unique among operations. |
| `type` | string | yes | One of the types below (lowercase). |
| `inputs` | array of strings | yes | Declared tensor ids, count per the table below. |
| `outputs` | array of strings | yes | Declared tensor ids, exactly one. |
| `attributes` | object | no | Only the attributes listed for the type. |

| Type | Inputs | Outputs | Attributes |
|---|---|---|---|
| `add` | 2 (a, b) | 1 | — |
| `multiply` | 2 (a, b) | 1 | — |
| `matmul` | 2 (a, b) | 1 | — |
| `relu` | 1 | 1 | — |
| `softmax` | 1 | 1 | `axis` (integer, default −1) |
| `layernorm` | 1 (x) or 3 (x, gamma, beta) | 1 | `axis` (integer, default −1), `epsilon` (number > 0, default 1e-5) |

`axis` counts from 0; negative values count from the last dimension. It must
be in `[-rank, rank)` of the first input (`AXR-209`).

Graph rules:

- Every referenced tensor must be declared (`AXR-206`).
- Each tensor is written by at most one operation (`AXR-207`).
- An operation may not read and write the same tensor (`AXR-208`).
- The graph must be acyclic (`AXR-210`). Operations may be listed in any
  order; AIXRay computes the execution order, preferring declaration order
  among operations that are ready at the same time, so the order is
  deterministic.
- Tensors that no operation reads or writes produce warning `AXR-211`.

Tensors that are read but never written are the workload's **inputs**.

#### Operation contracts

After the manifest is structurally valid, every operation is checked against
its contract (`AXR-3xx`). Contracts do not depend on the backend.

| Type | Data types | Shapes |
|---|---|---|
| `add`, `multiply` | All operands identical; numeric (not `bool`) | NumPy broadcasting: right-align the shapes; each dimension pair must be equal or contain a 1. The output has the broadcast shape. |
| `matmul` | Identical; numeric | `[M, K] x [K, N] -> [M, N]`. Both inputs 2-D (batched matmul is not in 1.0). |
| `relu` | Identical; numeric | Output shape = input shape. |
| `softmax` | Identical; floating-point | Output shape = input shape. Normalizes along `axis`. |
| `layernorm` | Identical; floating-point | Output shape = input shape. Normalizes along the single dimension `axis`. `gamma` and `beta`, if given, have shape `[x.shape[axis]]`. |

There is no implicit type promotion: mixing `f32` and `f64` in one operation
is an error (`AXR-301`). An operation's output must not have overlapping
strides (`AXR-308`).

#### Semantics

The CPU reference backend defines the expected result of each operation:

- `add`, `multiply`: elementwise, computed in the operand dtype.
- `matmul`: products accumulated in double precision, rounded once to the
  output dtype.
- `relu`: `max(x, 0)`; NaN stays NaN.
- `softmax`: `exp(x - max) / sum(exp(x - max))` along `axis`, in double
  precision. A slice containing NaN, or an infinity that makes `inf - inf`,
  becomes all NaN.
- `layernorm`: `(x - mean) / sqrt(var + epsilon)` along `axis`, with
  population variance (divide by N), in double precision; then
  `* gamma + beta` if given.

Other backends are compared against these results with the workload's
tolerances (Milestone 3).

### `checks`

| Field | Type | Default | Rules |
|---|---|---|---|
| `atol` | number | `1e-5` | Absolute tolerance, ≥ 0. |
| `rtol` | number | `1e-4` | Relative tolerance, ≥ 0. |

These are not used by `aixray run`. Differential testing (Milestone 3) will treat a candidate value `c` as matching
reference value `r` when `|c − r| ≤ atol + rtol · |r|`. The exact comparison
rules, including NaN and infinity handling, will be specified with that
milestone.

### `requirements`

| Field | Type | Rules |
|---|---|---|
| `backends` | array of strings | Backend names the workload may run on, e.g. `["cpu"]`. Identifiers, no duplicates. Empty or absent means any backend. Running on a backend not in the list is an error (`AXR-405`). |

### Versioning

`schema_version` changes only when an existing manifest would be read
differently. New optional fields can be added within 1.x; fields are never
removed or reinterpreted without a new major version.

## Command-line reference

```text
aixray <command> [options]
```

Every command accepts `--format=text|json` (default text), `--output=FILE`
(writes the full JSON result; for `report`, the Markdown), `--strict`
(warnings fail the command) and `--plugin=LIB.so` (repeatable).

Exit codes: **0** success · **1** a problem was found (invalid workload, failed
run or comparison, fuzzing failures, a regression, or any warning with
`--strict`) · **2** usage error or an output file could not be written.

Options take `--name=value` or `--name value`.
Numeric values must be the whole argument: `--atol=1e-5` works, while
`--atol=1e-5x`, `--atol=inf` and `--atol=nan` are usage errors (exit 2).
Tolerances and thresholds must be finite and non-negative; counts are whole
numbers with a stated minimum.

### validate

```bash
aixray validate <manifest.json> [--backend=NAME] [fault options]
```

Checks the schema (`AXR-0xx`), tensors (`AXR-1xx`), graph (`AXR-2xx`) and
operation contracts (`AXR-3xx`). With `--backend`, also checks that the
backend can run the workload (`AXR-4xx`). JSON output: `aixray.validate.v1`.

### run

```bash
aixray run <manifest.json> [--backend=cpu] [--output=run.json] [--values] [fault options]
```

Generates the inputs from the manifest seed, executes once, and prints min,
max, mean, NaN/Inf counts and a checksum for every tensor. `--output` writes an
`aixray.run.v1` file with every value (usable by `compare --reference-run`).
`--values` adds values to `--format=json` output on stdout. Warns `AXR-408`
when an output contains NaN or infinity.

### compare

```bash
aixray compare <manifest.json> [--reference=cpu] [--candidate=cpu-fast]
               [--atol=X] [--rtol=X] [--repeat=N] [--save-failure=DIR] [fault options]
aixray compare <manifest.json> --reference-run=a.json --candidate-run=b.json
```

Runs both backends on identical inputs (or loads two saved runs) and compares
every tensor: `|candidate − reference| ≤ atol + rtol·|reference|`, NaN matches
NaN, infinities must match exactly. Reports per-tensor mismatch counts, maximum
absolute and relative errors and the worst element, then **attribution**: the
first operation whose inputs match but whose output does not (`AXR-506`).
`--repeat=N` runs each backend N times and reports nondeterminism (`AXR-505`).
`--save-failure=DIR` writes `manifest.json`, `compare.json`, `report.md` and
`replay.sh` for a failing comparison. JSON: `aixray.compare.v1`.

### fuzz

```bash
aixray fuzz <manifest.json> [--reference=cpu] [--candidate=cpu-fast] [--cases=100] [--seed=0]
            [--max-dim=32] [--no-shapes] [--no-values] [--no-minimize]
            [--atol=X] [--rtol=X] [--save-dir=DIR] [fault options]
```

Generates `--cases` variants of the workload, deterministically from `--seed`:
dimension sizes remapped consistently to boundary or random sizes, inputs set
to edge constants, wide uniforms or large-offset normals, and a new seed per
case. Each variant is validated (invalid ones are counted by code), run on
both backends and compared. The first failure is minimized: fewer operations,
smaller dimensions, simpler values, seed 0, keeping only changes that still
fail the same way. `--save-dir` writes `case-NNNN.json` per failure,
`minimized.json`, `fuzz.json` and `report.md`. JSON: `aixray.fuzz.v1`.

### benchmark

```bash
aixray benchmark <manifest.json> [--backend=cpu] [--warmup=10] [--iterations=100] [--output=b.json] [fault options]
```

Measures cold start (allocation + inputs + first execution), execution time
(`execute()` only, after warm-up), end-to-end time (allocation + inputs +
execution) and memory (tensor bytes, peak RSS). Reports median, mean, min,
max, p10, p90, MAD and coefficient of variation; warns on high variance
(`AXR-605`) and too few iterations (`AXR-606`). JSON: `aixray.benchmark.v1`
with every sample and the environment.

### regression

```bash
aixray regression --baseline=FILE [--baseline=FILE ...] --current=FILE [--current=FILE ...]
                  [--threshold=5] [--noise-factor=3]
```

Compares benchmark files of the same workload (fingerprints must match,
`AXR-604`). With fewer than 3 files per side the strongest verdict is
*possible regression* (`AXR-601`); with 3+ independent runs per side, a change
above the threshold and beyond `noise-factor` between-run standard errors is a
*regression* (`AXR-602`, exit 1). Lists differing conditions (`AXR-603`) and
what to check next. See [benchmarking.md](benchmarking.md). JSON:
`aixray.regression.v1`.

### report

```bash
aixray report <result.json> [--output=report.md] [--format=markdown|json]
```

Renders any AIXRay result file as Markdown with the same sections: summary,
workload, environment, results, detected anomalies, evidence (facts),
possible causes (hypotheses, marked unverified) and reproduction.

### backends

```bash
aixray backends [--plugin=LIB.so ...] [--format=json]
```

Lists every backend with its operations and dtypes, layouts, rank and memory
limits, and whether it is deterministic.

### Fault options (mock backend)

`--inject` selects a fault and implies `--candidate=mock` (compare, fuzz) or
`--backend=mock` (validate, run, benchmark) unless a backend is named.

| Option | Values | Effect |
|---|---|---|
| `--inject` | `none` | Reference kernels, no fault |
| | `perturb` | Multiplies the middle element of the target's output by `1 + magnitude` |
| | `nan` | Sets that element to NaN |
| | `remainder-bug` | Every matmul drops the last product when K is not a multiple of 4 |
| | `fail` | The target operation reports an execution failure |
| | `delay` | Sleeps `delay-us` microseconds in the target operation |
| | `nondeterministic` | Perturbs on every second execution |
| `--target` | operation id | Operation the fault applies to (default: the first in execution order) |
| `--magnitude` | number | Relative error for `perturb`/`nondeterministic` (default 1e-3) |
| `--delay-us` | number | Delay for `delay` (default 1000) |

## The web app

A local browser front end for every AIXRay command. It runs on your machine,
drives the `aixray` binary, and needs nothing beyond Python's standard library.

![Compare tab: a fault injected into fc2 is localized and highlighted](images/web-app-compare.png)

### Start it

Build AIXRay first (`cmake --preset release && cmake --build --preset release`), then:

```bash
cd python
python3 -m aixray.ui                  # opens http://127.0.0.1:8765
python3 -m aixray.ui --port 9000 --no-browser
python3 -m aixray.ui --aixray /path/to/aixray
```

Or install the command: `pip install ./python`, then `aixray-ui`.

The server finds the binary from `--aixray`, the `AIXRAY_EXE` variable, your
`PATH`, or `build/{release,dev,asan}/aixray` in the repository.

### Layout

**Left: the workload.** A JSON editor with line numbers and an example picker
(the three examples plus the regression fixtures). *Format* pretty-prints,
*Open…* loads a file, *Save* downloads it. Below it, the **computation graph**
redraws as you type: graph inputs on the left (dashed), one row per dependency
level, each operation box showing its type, id and output shape.

**Right: actions and results**, one tab per command. Ctrl/Cmd+Enter runs the
current tab.

| Tab | What you do | What you see |
|---|---|---|
| Validate | Optionally pick a backend to check capabilities | VALID/INVALID, workload facts, diagnostics. Click a diagnostic (or press Enter on it) to select its line; error lines are marked in the gutter; failing operations are outlined in the graph |
| Run | Pick a backend (mock shows fault fields) | Per-tensor role, shape, min/max/mean, NaN/Inf, a value histogram and checksum; heatmaps of 2-D outputs |
| Compare | Reference, candidate, optional atol/rtol override, repeat count, fault | PASS/FAIL, per-tensor errors with a bar against `rtol`, the divergent operation highlighted in red in the graph, **Facts** and **Possible causes (not verified)** side by side, the reproduce command |
| Fuzz | Backends, cases, seed, max dimension, shape/value toggles, fault | Pass/fail/invalid/error bar, the **minimized reproducer** with its reduction steps and *Open in editor*, every failing case with its mutation |
| Benchmark | Backend, warm-up, iterations, fault (try `delay`) | Timing table, a per-iteration chart with the median, memory and environment. **+ Baseline** / **+ Current** collect runs; **Check for regression** gives the verdict |

Every result has **JSON** and **Report (.md)** download buttons.

**Your work is protected.** Loading an example, opening a file or opening a
fuzz reproducer asks first if you have edited the manifest since it was
loaded; so does closing the page. **Save** downloads the file but does not
turn this off, because the page cannot tell whether the download completed. **Clear** asks before discarding benchmark runs.

**Keyboard.** Tab reaches every control and shows a focus outline. In the
tab bar, the arrow keys, Home and End switch tabs. On narrow screens the
editor and graph stack above the tabs, and the tab bar scrolls sideways.

![Fuzz tab: the remainder bug minimized to a 1×1 matmul](images/web-app-fuzz.png)

### Things to try

1. Load `mlp_block`, open **Compare**, choose candidate `mock`, fault `perturb`,
   target `fc2`. The graph highlights `fc2`; the facts show its inputs match.
2. Load `matmul_relu`, open **Fuzz**, candidate `mock`, fault `remainder-bug`.
   Then *Open in editor* and **Compare** the 1×1 reproducer.
3. Load `layernorm_large_mean` and **Compare** with the default `cpu-fast`
   candidate: a real precision bug (one-pass variance) found by fuzzing.
4. In **Benchmark**, add three runs of `cpu` to Baseline and three runs of
   `mock` with fault `delay` to Current, then **Check for regression**.

### Security

- Listens on 127.0.0.1 only.
- Every API call needs a random per-session token that is embedded in the
  page, and a `127.0.0.1`/`localhost` Host header. Other websites can neither
  read the token nor pass the Host check (DNS rebinding).
- It runs only the `aixray` binary, with arguments built from validated fields
  (identifiers, bounded integers, numbers). It never uses a shell.
- Manifests and results are written to a private temporary directory that is
  deleted when the server stops.
- A Content-Security-Policy allows scripts from the app itself only.
- Plugins cannot be loaded from the web app.

### API

All endpoints take and return JSON and need the `X-AIXRay-Token` header.

| Endpoint | Body | Runs |
|---|---|---|
| `GET /api/info` | | version, `backends --format=json`, examples |
| `POST /api/validate` | `manifest`, `backend?` | `aixray validate` |
| `POST /api/run` | `manifest`, `backend`, faults | `aixray run --values` |
| `POST /api/compare` | `manifest`, `reference`, `candidate`, `atol?`, `rtol?`, `repeat?`, faults | `aixray compare` |
| `POST /api/fuzz` | `manifest`, backends, `cases`, `seed`, `max_dim`, `shapes`, `values`, faults | `aixray fuzz` |
| `POST /api/benchmark` | `manifest`, `backend`, `warmup`, `iterations`, faults | `aixray benchmark` |
| `POST /api/regression` | `baseline: [doc]`, `current: [doc]`, `threshold?` | `aixray regression` |
| `POST /api/report` | `document` | `aixray report` |

Faults: `inject`, `target`, `magnitude`, `delay_us`. Each response is
`{"exit_code", "result", "command"}`, where `result` is the command's JSON
document.

## Backends and plugins

A backend executes a validated workload. AIXRay ships one backend, `cpu`,
the reference implementation. Further backends (a mock backend with failure
injection, then a real accelerator) implement the same interface.

Header: [`include/aixray/backend.hpp`](../include/aixray/backend.hpp).

### Responsibilities

```text
            aixray run / run_workload()
                       |
  manifest validation  |  load_manifest()              AXR-0xx..2xx
  operation contracts  |  validate_contracts()         AXR-3xx
  capability check     |  check_backend_support()      AXR-402..405, 407, 409
                       |
  allocate HostTensors, generate graph inputs from the seed
                       |
             Backend::execute()  ---------------------  AXR-406 on failure
                       |
  output health check (NaN / Inf)                      AXR-408
```

The engine does everything except the computation. A backend only has to:

1. Describe what it supports (`BackendCapabilities`).
2. Execute the operations in `workload.execution_order`, writing results into
   the provided tensors.

### Capabilities

```cpp
struct BackendCapabilities {
  std::string name;          // used with --backend and in requirements.backends
  std::string kind;          // "reference", "mock" or "accelerator"
  std::string description;
  std::vector<std::pair<OpType, std::vector<DType>>> operations;
  bool strided_tensors;      // false: every tensor must be row-major contiguous
  std::size_t max_rank;
  std::int64_t max_tensor_bytes;  // 0 = no limit
  std::int64_t max_total_bytes;   // 0 = no limit
  bool deterministic;        // same inputs -> bit-identical outputs
};
```

Capabilities are checked before execution, so a backend never receives a
workload it declared it cannot run. Be accurate: an unsupported case that
slips through becomes an `AXR-406` execution failure instead of a clear
capability diagnostic.

### Execution

```cpp
virtual ExecutionStatus execute(const Workload& workload, std::vector<HostTensor>& tensors) = 0;
```

- `tensors[i]` corresponds to `workload.tensors[i]`. Graph inputs hold their
  generated values; all other tensors are zero-filled.
- Each `HostTensor` owns 64-byte-aligned host memory sized for its strides.
  Address elements through `descriptor().strides` (in elements); never assume
  a contiguous layout unless `strided_tensors` is false.
- Write every non-input tensor, including intermediates. Differential testing
  compares intermediates to localize where results diverge.
- Return `ExecutionStatus::failure(message, operation_id)` on error. Do not
  throw; the engine converts stray exceptions into `AXR-406`, but without the
  failing operation.
- A device backend copies inputs to the device, runs, and copies every tensor
  back before returning.

### Registering a backend

```cpp
BackendRegistry registry = BackendRegistry::with_builtin_backends();
registry.add("mybackend", [] { return std::make_unique<MyBackend>(); });
```

Built-in backends are added in `BackendRegistry::with_builtin_backends()`.
Loading backends from shared libraries is planned for Milestone 6 and must
not execute untrusted code without isolation.

### The CPU reference backend

- All six operations for `f32` and `f64`; any strided layout; rank ≤ 8.
- Kernels are in [`src/backend/cpu/cpu_backend.cpp`](../src/backend/cpu/cpu_backend.cpp),
  callable directly through `cpu::run_operation()`.
- Matmul, softmax and layernorm accumulate in double and round once.
- Single-threaded and deterministic. It is written for correctness, not speed.
- Limits: 2 GiB per tensor, 8 GiB in total.

Its correctness is checked against an independent NumPy implementation
(`python/tests/test_cpu_reference.py`), operation by operation, to within
four units in the last place.

### Built-in candidate and test backends

| Backend | Kind | Purpose |
|---|---|---|
| `cpu-fast` | candidate | Loops ordered for the cache (i-k-j matmul), arithmetic in the tensor dtype, one-pass layernorm variance. A realistic "optimized" implementation; it passes the examples within tolerance and fails on inputs where float accumulation or cancellation matters. |
| `mock` | mock | Runs the reference kernels, then applies a fault chosen with options (`inject`, `target`, `magnitude`, `delay_us`). Declares f32-only, contiguous-only capabilities. Not evidence of compatibility with any real device. |

### Backend options

`BackendRegistry::create(name, options)` passes a string map to the factory.
Factories throw `std::invalid_argument` for keys or values they do not accept;
the CLI reports that as `AXR-410`. `cpu` and `cpu-fast` take no options.

### Plugins

A plugin is a shared library exporting four C functions (see
[`include/aixray/plugin.hpp`](../include/aixray/plugin.hpp)):

```cpp
AIXRAY_PLUGIN_EXPORT int aixray_plugin_abi_version();            // return aixray::kPluginAbiVersion
AIXRAY_PLUGIN_EXPORT const char* aixray_plugin_name();           // backend name, e.g. "example"
AIXRAY_PLUGIN_EXPORT aixray::Backend* aixray_plugin_create(const aixray::BackendOptions*);
AIXRAY_PLUGIN_EXPORT void aixray_plugin_destroy(aixray::Backend*);
```

```bash
aixray backends --plugin=build/release/aixray_example_plugin.so
aixray compare examples/valid/matmul_relu.json --candidate=example --plugin=build/release/aixray_example_plugin.so
```

- Plugins exchange C++ objects with AIXRay, so build them against the same
  headers with the same compiler and standard library. A mismatched
  `kPluginAbiVersion` is refused (`AXR-411`).
- Plugins run in the AIXRay process with its privileges. AIXRay loads them
  only when `--plugin` names them, never automatically and never from the web
  app. Load only code you trust.
- The library stays loaded for as long as any backend it created exists.
- [`examples/plugins/example_backend.cpp`](../examples/plugins/example_backend.cpp)
  is a complete plugin (matmul, add, relu; f32; contiguous) built as
  `aixray_example_plugin.so`.

A real GPU backend fits the same interface: copy inputs to the device in
`execute()`, run the kernels in `workload.execution_order`, copy every tensor
back, and declare its dtypes, layouts and memory limits in its capabilities.

## Diagnostic codes

Every problem AIXRay reports carries a stable code of the form `AXR-NNN`.
Codes are never renumbered or reused once released, so scripts and CI jobs
can match on them. Messages and hints may be reworded between releases;
codes and severities will not change without a release note.

Each diagnostic has a **severity**:

- **error** — the manifest cannot be used. `aixray validate` exits with 1.
- **warning** — the manifest is usable but probably not what you meant.
  `aixray validate --strict` treats warnings as failures.
- **info** — context: a finding that is neither good nor bad by itself
  (where a divergence starts, a measured improvement).

`aixray run` exits with 1 when any error is reported, including execution
failures.

A diagnostic also records the JSON Pointer (`at:`) and line/column of the
offending value, plus `expected`, `received` and a `hint` where useful.

### Ranges

| Range | Area | Status |
|---|---|---|
| `AXR-0xx` | Manifest file and document structure | Implemented |
| `AXR-1xx` | Tensor descriptors | Implemented |
| `AXR-2xx` | Operations and graph structure | Implemented |
| `AXR-3xx` | Operation contracts (shape, dtype, layout compatibility) | Implemented |
| `AXR-4xx` | Backends and execution (capabilities, failures, output health) | Implemented |
| `AXR-5xx` | Differential comparison and attribution | Implemented |
| `AXR-6xx` | Benchmarking and regression analysis | Implemented |

### AXR-0xx: manifest structure

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-001` | error | Manifest file cannot be read | The path does not exist, is not a regular file, cannot be read, or is larger than 64 MiB. |
| `AXR-002` | error | Manifest is not valid JSON | Syntax error: trailing comma, comment, unterminated string, leading zero, number out of range, nesting deeper than 128 levels, etc. |
| `AXR-003` | error | Manifest root is not a JSON object | The document is an array, string, number, … |
| `AXR-004` | error | Required field is missing | A required field such as `seed`, `tensors`, or a tensor's `dtype` is absent. |
| `AXR-005` | error | Field has the wrong type | E.g. `"seed": "42"`, a non-integer dimension (`8.5`), or a non-string tensor reference. |
| `AXR-006` | error | Unsupported schema version | `schema_version` is not `"1.0"`. Validation stops here because the rest of the document cannot be interpreted. |
| `AXR-007` | warning | Unknown field | A field the schema does not define. It is ignored. The hint suggests a close match (e.g. `descripton` → `description`). |
| `AXR-008` | error | Duplicate key in object | The same key appears twice in one object. JSON readers disagree on which value wins, so this is rejected. |
| `AXR-009` | error | Invalid field value | A value has the right type but is not allowed: negative or oversized seed, malformed workload name, negative tolerance, duplicate output or backend entry. |
| `AXR-010` | error | Required list is empty | `tensors`, `operations` or a present `outputs` list is empty. |

### AXR-1xx: tensor descriptors

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-101` | error | Invalid tensor id | The id does not match `[A-Za-z_][A-Za-z0-9_.-]{0,127}`. |
| `AXR-102` | error | Duplicate tensor id | Two tensors share an id. |
| `AXR-103` | error | Unsupported tensor rank | The shape has 0 or more than 8 dimensions. |
| `AXR-104` | error | Invalid tensor dimension | A dimension is less than 1. Zero-sized tensors are not supported in schema 1.0. |
| `AXR-105` | error | Unknown data type | `dtype` is not one of `f16`, `bf16`, `f32`, `f64`, `i8`, `i32`, `i64`, `bool`. Common spellings like `float32` get a hint. |
| `AXR-106` | error | Unknown tensor layout | `layout` is not `contiguous` or `strided`. |
| `AXR-107` | error | Strides do not match tensor rank | `strides` has a different length from `shape`. |
| `AXR-108` | error | Invalid stride | A stride is less than 1. Zero (broadcast) and negative strides are not supported in schema 1.0. |
| `AXR-109` | error | Layout and strides disagree | `layout` is `contiguous` but `strides` are not row-major, or `layout` is `strided` but no `strides` are given. |
| `AXR-110` | error | Tensor size overflows 64 bits | The element count, byte size, or storage reachable through the strides does not fit in a signed 64-bit integer. |
| `AXR-111` | warning | Strides may make elements overlap | The strides could map two different indices to the same memory element. The check is conservative: it never misses an overlap, but can flag unusual layouts that do not actually overlap. |
| `AXR-112` | error | Invalid input initializer | `init` has an unknown `distribution`, a parameter that distribution does not take, a non-numeric parameter, `low >= high` for uniform, or `std <= 0` for normal. |
| `AXR-113` | warning | Initializer on a computed tensor is ignored | A tensor written by an operation has an `init`. Only graph inputs are initialized. |

### AXR-2xx: operations and graph

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-201` | error | Invalid operation id | The id does not match the identifier rule above. |
| `AXR-202` | error | Duplicate operation id | Two operations share an id. |
| `AXR-203` | error | Unsupported operation type | `type` is not a schema 1.0 operation. Names are lowercase; `MatMul` gets a hint for `matmul`. |
| `AXR-204` | error | Wrong number of inputs | E.g. `matmul` with one input, or `layernorm` with two. |
| `AXR-205` | error | Wrong number of outputs | Every schema 1.0 operation has exactly one output. |
| `AXR-206` | error | Reference to undeclared tensor | An operation input/output, or an entry in `outputs`, names a tensor that is not declared. The hint suggests a close match. |
| `AXR-207` | error | Tensor written by more than one operation | Two operations write the same tensor. Graphs are single-assignment. |
| `AXR-208` | error | Operation reads and writes the same tensor | In-place updates are not supported in schema 1.0. |
| `AXR-209` | error | Invalid operation attribute | Unknown attribute for the operation type, `axis` out of range for the input's rank, or `epsilon` not positive. |
| `AXR-210` | error | Dependency cycle | Operations cannot be ordered. The message lists every operation that is part of, or depends on, the cycle. |
| `AXR-211` | warning | Tensor is never used | A declared tensor is not read or written by any operation. |
| `AXR-212` | error | Declared output is not produced | An entry in `outputs` is a tensor no operation writes (for example, a graph input). |

### AXR-3xx: operation contracts

Contracts are backend-independent rules about an operation's operands. They
are checked by `aixray validate` and before every `aixray run`, after the
manifest itself is valid. Each diagnostic points at the operation.

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-301` | error | Operand data types differ | The inputs and output of one operation do not all have the same dtype. There is no implicit type promotion. |
| `AXR-302` | error | Data type not valid for operation | `bool` for any operation, or a non-floating dtype for `softmax` or `layernorm`. |
| `AXR-303` | error | Output shape does not match operation result | The declared output shape differs from the shape the operation produces (the broadcast shape, `[M, N]` for matmul, or the input shape). |
| `AXR-304` | error | Operand shapes cannot be broadcast | `add`/`multiply` inputs are not compatible under NumPy broadcasting: right-aligned dimensions must be equal or 1. |
| `AXR-305` | error | Operand rank not valid for operation | A `matmul` input is not 2-dimensional. |
| `AXR-306` | error | MatMul inner dimensions differ | `[M, K] x [K', N]` with `K != K'`. |
| `AXR-307` | error | Normalization parameter has the wrong shape | A `layernorm` gamma or beta is not 1-D with the size of the normalized axis. |
| `AXR-308` | error | Output tensor strides may overlap | An operation writes a tensor whose strides may alias elements. Overlapping views are only allowed as inputs (see `AXR-111`). |

### AXR-4xx: backends and execution

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-401` | error | Unknown backend | `--backend` names a backend that is not compiled into this build. `aixray backends` lists them. |
| `AXR-402` | error | Operation not supported by backend | The backend does not implement an operation type used by the workload. |
| `AXR-403` | error | Data type not supported by backend | The backend implements the operation, but not for this dtype. The CPU reference backend supports `f32` and `f64`. |
| `AXR-404` | error | Layout not supported by backend | The backend requires contiguous tensors and a tensor is strided. |
| `AXR-405` | error | Backend excluded by workload requirements | The manifest's `requirements.backends` does not include the selected backend. |
| `AXR-406` | error | Backend execution failed | The backend reported a failure or threw while executing. The message names the operation when known. This is a backend fault, not a manifest error. |
| `AXR-407` | error | Workload exceeds backend memory limit | One tensor, or all tensors together, need more memory than the backend allows. |
| `AXR-408` | warning | Output contains NaN or infinity | After a successful run, an output tensor has non-finite values. Counts are in the message; inspect intermediates with `--output`. |
| `AXR-409` | error | Tensor rank not supported by backend | A tensor's rank exceeds the backend's maximum. |
| `AXR-410` | error | Invalid backend option | A backend rejected its options: an unknown fault name, a non-numeric magnitude, or options given to a backend that takes none (`cpu`, `cpu-fast`). |
| `AXR-411` | error | Backend plugin could not be loaded | `--plugin` names a file that cannot be opened, lacks the required exported functions, reports an empty name, or was built for a different plugin ABI version. |

### AXR-5xx: differential comparison

Produced by `aixray compare` and `aixray fuzz`. An element matches when both
values are NaN, both are the same infinity, or both are finite and
`|candidate − reference| ≤ atol + rtol · |reference|`.

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-501` | error | Values differ beyond tolerance | Finite values of a computed tensor violate the tolerance. The message gives the count, the worst element's index and both values; `expected` states the rule, `received` the largest absolute and relative errors. |
| `AXR-502` | error | NaN or infinity differs from reference | An element is NaN or infinite in one run but not the other (or the infinities have different signs). |
| `AXR-503` | error | Runs used different inputs | An input tensor differs between the runs, so the outputs cannot be compared. Typically two run files from different seeds or manifests. |
| `AXR-504` | error | Runs are not comparable | A run file does not match the manifest: a tensor is missing, or its shape, dtype or value count differs. |
| `AXR-505` | error | Repeated runs gave different results | With `--repeat=N`, a backend produced different bits for the same inputs. The hint distinguishes backends that declare themselves deterministic. |
| `AXR-506` | info | First divergent operation | Attribution: this operation's inputs match the reference but its output does not. This is a fact about where the difference starts, not about why. |
| `AXR-507` | error | Result file cannot be used | A run or benchmark file cannot be read, is not JSON, has the wrong `format`, or records a failed run. |
| `AXR-508` | info | Divergence could not be localized | The first divergent operation's inputs already differ, so the origin cannot be identified from the comparison. |

### AXR-6xx: benchmarking and regression analysis

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-601` | warning | Possible performance regression | The median slowed down by at least the threshold, but either fewer than 3 independent runs per side were given (so run-to-run variation cannot be ruled out) or the change is within the measured noise. |
| `AXR-602` | error | Performance regression | The median slowed down by at least the threshold, the change exceeds `noise-factor` × the between-run standard error, and each side has at least 3 independent runs. |
| `AXR-603` | warning | Measurement conditions differ | Backend, compiler, build type, CPU, OS or AIXRay version differ between baseline and current. The timing change may come from that difference. |
| `AXR-604` | error | Benchmarks measure different workloads | The workload fingerprints (tensors and operations, ignoring name and seed) differ. |
| `AXR-605` | warning | High timing variance | The coefficient of variation of the measured iterations exceeds 10%. |
| `AXR-606` | warning | Too few measured iterations | Fewer than 10 measured iterations. |
| `AXR-607` | info | Performance improvement | The median sped up by at least the threshold, beyond the between-run noise, with at least 3 runs per side. |

Graph checks (`AXR-206` to `AXR-212`) run only when the manifest has no
structural errors, so one mistake does not cascade into many reports.

## Benchmarking and regression detection

### What is measured

| Metric | Covers | Samples |
|---|---|---|
| Cold start | tensor allocation + input generation + the first execution | 1 |
| Execution | `Backend::execute()` only, after `--warmup` unmeasured runs | `--iterations` |
| End-to-end | allocation + input generation + execution | min(iterations, 30) |
| Compilation | reported as `null`: no current backend compiles | — |
| Memory | bytes of tensor storage; peak resident set size of the process | 1 |

Each metric reports median, mean, min, max, p10, p90, median absolute
deviation (MAD) and coefficient of variation (CV). Every sample is kept in the
JSON file, together with the environment (AIXRay version, compiler, build
type, OS, CPU model, hardware threads), the workload fingerprint and seed, and
the exact command.

Warnings: `AXR-605` when CV > 10%, `AXR-606` when fewer than 10 iterations.

### Why one run per side is not enough

The same benchmark, run as separate processes on one machine, produced
execution medians of 1.90, 2.31, 2.33, 2.50 and 3.18 ms, while each run was
internally steady (MAD ≈ 0.02 ms). Within-run statistics capture iteration
noise but not run-to-run shifts (CPU frequency, cache and memory placement,
other processes). A test built only on within-run noise would have called the
+21.7% difference between two identical runs a regression.

So AIXRay separates two verdicts:

| Runs per side | Noise estimate | Strongest verdict |
|---|---|---|
| 1–2 | within-run: 3 × combined standard error of the medians (σ ≈ 1.4826·MAD, SE ≈ 1.2533·σ/√n). A lower bound | **possible regression** (`AXR-601`, exit 0) |
| ≥ 3 | between-run: 3 × the Welch standard error of the run medians, never less than the within-run bound | **regression** (`AXR-602`, exit 1) |

A change counts only if it is at least `--threshold` percent (default 5)
**and** larger than the noise bound. Improvements are reported symmetrically
(`AXR-607`) with 3+ runs per side.

Measured on the same machine:

| Comparison | Change | Verdict |
|---|---|---|
| `cpu-fast` vs itself, 1 + 1 runs | +21.7% | POSSIBLE REGRESSION (cannot rule out run-to-run noise) |
| `cpu-fast` vs itself, 3 + 3 runs | +2.1% | NO CHANGE |
| `cpu-fast` → `cpu`, 3 + 3 runs | +551% | REGRESSION |

### Comparability

- Files must describe the same workload: equal fingerprints (tensors and
  operations; name and seed excluded). Otherwise `AXR-604`, not comparable.
- Differences in backend, compiler, build type, CPU, OS or AIXRay version are
  listed as facts (`AXR-603`): the change may come from them.
- The report recommends what to check next: build configuration, compiler and
  runtime versions, input dimensions, memory, and repeating under controlled
  conditions. These are recommendations, not conclusions.

### Recommended procedure

```bash
for i in 1 2 3; do aixray benchmark w.json --iterations=100 --output=base$i.json; done
# change the code, rebuild
for i in 1 2 3; do aixray benchmark w.json --iterations=100 --output=cur$i.json; done
aixray regression --baseline=base1.json --baseline=base2.json --baseline=base3.json \
                  --current=cur1.json --current=cur2.json --current=cur3.json
```

`scripts/run_benchmarks.sh` does this for every example. Use a Release
build, an otherwise idle machine, and the same power settings for both sides.

## Testing

Testing is part of every change: new rules come with unit tests and a fixture,
kernels are checked against an independent implementation, and the whole
suite runs under sanitizers in CI.

```bash
scripts/check.sh            # what CI runs: format, lint, clang-tidy, types, build, every test
scripts/check.sh --browser  # also the web app in headless Chrome
cmake --preset dev && cmake --build --preset dev && ctest --preset dev    # just build and test
cmake --preset asan && cmake --build --preset asan && ctest --preset asan # under ASan + UBSan
scripts/run_tests.sh                                                      # both, plus a summary
```

### Suites

| Suite | Where | Runs as | Covers |
|---|---|---|---|
| Unit tests (117) | `tests/unit/` | `unit` | JSON reader (grammar, positions, 64-bit integers, depth limit), tensor math (strides, overflow, overlap), graph ordering and cycles, every manifest and contract rule, CPU kernels against hand-computed values, RNG golden values, capability checks, execution engine, comparator rules, attribution, mock faults, nondeterminism detection, run-file round trip, manifest writer round trip, fuzz determinism and validity, minimizer, benchmark statistics, regression verdicts, Markdown reports, plugin loading, diagnostic-code documentation |
| Example fixtures | `examples/valid`, `examples/invalid` | `cli.valid.*`, `cli.run.*`, `cli.invalid.*` | every valid example validates and runs; every invalid example fails with the code in its file name |
| CLI workflows | `tests/integration/` | `cli.*` | compare pass/fail, fuzz finds and minimizes the remainder bug, unknown backend, JSON output, and a full run → compare-files → save-failure → replay → benchmark → regression → fuzz → report chain |
| Regression fixtures | `tests/regression/` | `regression.*` | minimized failures that must keep being detected (remainder bug; layernorm cancellation in `cpu-fast`) |
| NumPy cross-check | `python/tests/test_cpu_reference.py` | `python.cpu_reference` | each operation's output recomputed from its recorded inputs in float64 NumPy, agreeing within 4·eps relative plus 4·eps absolute (eps of the tensor's dtype); generated workloads (broadcasting, transposed/padded strides, axis 0, f64, normal inputs); inputs bit-identical to `python/aixray/rng.py`; reproducibility and layout independence |
| Web app | `python/tests/test_ui_server.py` | same | every endpoint, token and Host checks, path traversal, input validation |
| Web app in Chrome | `python/tests/e2e_ui.py` | `check.sh --browser` | confirmations before replacing unsaved edits or clearing runs; keyboard-only tabs (arrow keys, Home, End) and diagnostics; visible focus; no sideways scrolling, clipped tabs or squeezed text at 375 px; text contrast ≥ 4.5:1 |
| JSON fuzz target | `tests/fuzz/json_fuzzer.cpp` | `fuzz.json_corpus` | replays the seed corpus; with Clang, a libFuzzer binary (CI runs it for 60 s) |

The Python tests run when Python 3 with `numpy` and `pytest` is available
(`pip install -r python/requirements-dev.txt`). CMake skips them otherwise
and says so; `scripts/check.sh` refuses to run without them, so the check
cannot pass while silently skipping them.

### Sanitizers

`AIXRAY_SANITIZE=address,undefined` (the `asan` preset) builds everything with
AddressSanitizer and UndefinedBehaviorSanitizer, `-fno-sanitize-recover=all`.
The whole suite, including the Python tests that call the binary, runs this
way in CI.

### Fuzzing

Two kinds:

- **Input fuzzing** of the JSON reader and manifest validator:
  ```bash
  cmake -S . -B build/fuzz -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
        -DAIXRAY_BUILD_FUZZERS=ON -DAIXRAY_SANITIZE=address,undefined
  cmake --build build/fuzz --target aixray_json_fuzzer
  ./build/fuzz/aixray_json_fuzzer -max_total_time=300 tests/fuzz/corpus
  ```
- **Differential fuzzing** of backends with `aixray fuzz`: generated workload
  variants run on a reference and a candidate. This found the two `cpu-fast`
  weaknesses kept in `tests/regression/`.

### Verification results for v0.1.0

| Check | Result |
|---|---|
| GCC 13 Debug, `-Werror` | 37/37 CTest entries, 117/117 unit tests |
| Clang 18 Release, `-Werror` | 37/37 |
| GCC ASan + UBSan | 37/37, no reports |
| Python (NumPy cross-check + web app) | 16/16 |
| Random graphs vs NumPy under ASan | 300 graphs, 783 operations, 0 mismatches |
| Mutated manifests under ASan | 1,500 cases, 0 crashes |
| Web app in headless Chrome | all five tabs and the regression check, 0 console errors |

### Adding tests

- A new diagnostic: unit test + `examples/invalid/AXR-NNN_<what>.json` +
  a row in `docs/diagnostic-codes.md` (a unit test fails without it).
- A new kernel or numerical change: keep `python/tests/test_cpu_reference.py`
  passing; add a generated workload there if it exercises a new path.
- A bug found by fuzzing: save the minimized manifest in `tests/regression/`
  and add a `regression.*` test in `tests/CMakeLists.txt`.

### Verification results for v0.1.1

| Check | Result |
|---|---|
| `scripts/check.sh --browser` (GCC 13 Debug, `-Werror`) | all steps pass: clang-format, ruff, mypy, clang-tidy (0 findings), 47/47 CTest, 30/30 browser checks |
| Clang 18 Release, `-Werror` | 47/47 |
| GCC ASan + UBSan | 47/47, no reports |
| CLI output before vs after the refactor | identical for 72 commands (timings excepted); an independent review repeated this with 160+ commands |
| `check.sh` negative tests | fails on a planted format error, type error, failing test and clang-tidy finding |

## Demonstrations

Five demonstrations, each runnable from the repository root after
`cmake --preset release && cmake --build --preset release`. `scripts/demo.sh`
runs all five. Each also works in the web app.

```bash
A=./build/release/aixray
```

### 1. Contract validation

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

### 2. Numerical correctness

A candidate produces a wrong value; AIXRay detects it and names the operation.

```bash
$A compare examples/valid/mlp_block.json                                  # cpu-fast: PASS
$A compare examples/valid/mlp_block.json --inject=perturb --target=fc2    # FAIL at fc2
$A compare examples/valid/mlp_block.json --inject=nan --target=act1       # AXR-502 at act1
```

Expected: the second command reports `AXR-501` for `logits` and `probs` and
`AXR-506` *Divergence starts at operation 'fc2'*, with facts (fc2's inputs
match) and hypotheses (a single wrong element points to an indexing error).

### 3. Automated edge-case discovery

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

### 4. Performance regression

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

### 5. Backend portability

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

## Roadmap

A milestone is marked done only when it meets its acceptance criteria.

| Milestone | Status |
|---|---|
| 0 Repository foundation | done |
| 1 Workload representation | done |
| 2 CPU execution and contracts | done |
| 3 Differential testing | done |
| 4 Fuzzing and minimization | done |
| 5 Performance diagnostics | done |
| 6 Accelerator extension | plugin interface done; real GPU backend pending hardware |
| 7 Diagnostic reporting | done |
| 8 Stabilization and release | done (v0.1.0) |

### Milestone 0: Repository foundation
- [x] CMake with `dev`, `release`, `asan` presets; Apache-2.0; layout; docs
- [x] CI: GCC and Clang × Debug and Release, warnings as errors; sanitizer job

### Milestone 1: Workload representation
- [x] Tensor, operation and graph models; JSON manifest parser with positions
- [x] Schema validation with stable codes; `aixray validate`

### Milestone 2: CPU execution and contracts
- [x] Contract validator (`AXR-3xx`); backend interface and capability checks (`AXR-4xx`)
- [x] Aligned strided host tensors; reference kernels for six operations
- [x] Platform-independent seeded inputs; execution engine; `aixray run`
- [x] Kernels cross-checked against NumPy within 4·eps (relative and absolute)

### Milestone 3: Differential testing
- [x] Comparator with configurable atol/rtol and NaN/Inf rules (`AXR-5xx`)
- [x] Failure attribution: first divergent operation, facts and hypotheses
- [x] `cpu-fast` candidate and `mock` backend with six injectable faults
- [x] Nondeterminism detection (`--repeat`); comparison of saved run files
- [x] Failing cases saved with manifest, result, report and replay script

### Milestone 4: Fuzzing and minimization
- [x] Deterministic shape and value mutation; invalid configurations classified
- [x] Minimizer: graph pruning, dimension shrinking, value simplification
- [x] Regression fixtures from minimized failures
- [ ] Python Hypothesis strategies on top of the CLI (the C++ fuzzer covers the need today)

### Milestone 5: Performance diagnostics
- [x] Cold start, execution, end-to-end timing; memory; environment metadata
- [x] Noise-aware regression detection across independent runs
- [x] JSON and Markdown reports

### Milestone 6: Accelerator extension
- [x] Backend plugin interface (`dlopen`, ABI version check) and example plugin
- [ ] First real GPU backend (CUDA or ROCm) on accessible hardware
- [ ] Device metadata collection; CPU/GPU comparison on real hardware

### Milestone 7: Diagnostic reporting
- [x] Diagnostic categories, evidence, facts vs hypotheses, reproduction instructions
- [x] Unknown causes reported as unknown

### Milestone 8: Stabilization
- [x] Sanitizer builds, libFuzzer target, CLI error messages, documentation
- [x] Web app; release v0.1.0

### After v0.1.0

- Real accelerator backend; device timing and memory metadata.
- Batched matmul, convolution, reductions; scalars and zero-sized tensors (schema 1.1).
- Cross-compiler differential testing; graph-level minimization across backends.
- MLIR import; execution-trace ingestion for performance attribution.
- Research question: can a unified workload-validation system identify the
  layer responsible for an AI execution failure more accurately and
  reproducibly than testing components independently?

## Design decisions

### 0001: In-house JSON reader for manifests

- **Status:** accepted
- **Date:** 2026-11-16

#### Context

Manifests are JSON. The obvious choice is a library such as nlohmann/json,
simdjson or RapidJSON. AIXRay's requirements are unusual in three ways:

1. Every diagnostic must point at a line and column. Most popular C++ JSON
   libraries do not keep source positions for parsed values.
2. Seeds are unsigned 64-bit integers and must round-trip exactly. Several
   libraries store numbers as doubles or require configuration to avoid that.
3. Duplicate object keys must be reported, not silently resolved.

#### Decision

Implement a small strict RFC 8259 reader (`src/core/json.cpp`, ~400 lines)
that keeps positions, the exact number lexeme, and duplicate keys. It
enforces a nesting limit, rejects lone UTF-16 surrogates and numbers that
overflow a double, and is covered by unit tests and a mutation fuzz pass
under AddressSanitizer.

#### Consequences

- The core library has no third-party runtime dependency.
- We own the parser's correctness. A libFuzzer target for it belongs in the
  sanitizer work of Milestone 8.
- Writing JSON (reports, results) uses small helpers (`json::quote`,
  `json::format_number`). If report generation grows complex, revisit this
  decision for the writer side only.

### 0002: Restrictions in manifest schema 1.0

- **Status:** accepted
- **Date:** 2026-11-16

#### Context

The schema is the contract every later module (contracts, backends, fuzzing,
reports) builds on. Every feature accepted now must be supported forever
within 1.x. Starting strict and relaxing later is backward compatible;
the reverse is not.

#### Decision

Schema 1.0 deliberately excludes:

| Excluded | Diagnostic | Why |
|---|---|---|
| Scalars (rank 0) and rank > 8 | `AXR-103` | Rank 0 complicates every shape rule; 8 covers the target operations with room to spare. |
| Zero-sized dimensions | `AXR-104` | Valid in frameworks and a good fuzzing edge case, but every kernel needs explicit empty-tensor semantics first. Candidate for 1.1. |
| Zero (broadcast) and negative strides | `AXR-108` | Broadcast strides create intentional aliasing; negative strides need an explicit base offset. Both need storage-offset support. |
| In-place operations | `AXR-208` | Keeps graphs single-assignment, so differential testing can compare every intermediate. |
| Multiple producers per tensor | `AXR-207` | Same reason. |
| Implicit broadcasting | (Milestone 2) | To be decided with operation contracts. |

Other choices:

- `seed` is required. A workload without a seed cannot be reproduced.
- Strides are counted in elements, not bytes, so they are independent of
  dtype. Byte alignment requirements will be expressed by backend contracts.
- Unknown fields are warnings, not errors, so manifests written for a newer
  1.x minor version still load in older tools. Typos are caught by the
  "did you mean" hint and by `--strict` in CI.
- Operation names are lowercase and matched exactly.

#### Consequences

Some realistic layouts (broadcast views, negative-stride flips) cannot be
expressed yet. Each one can be added as an opt-in 1.x feature with its own
validation rules.

### 0003: Reference numerics, broadcasting and input generation

- **Status:** accepted
- **Date:** 2026-11-16

#### Context

Milestone 2 makes AIXRay execute workloads. The CPU backend's results become
the reference that every other backend is compared against, so its behaviour
must be precisely defined and stable.

#### Decisions

**Broadcasting.** `add` and `multiply` follow NumPy broadcasting. It is the
convention users already know from NumPy and PyTorch, and it makes the most
common pattern, a bias add (`[N, D] + [D]`), expressible without extra
tensors. The output shape must equal the broadcast shape exactly.

**No type promotion.** All operands of an operation share one dtype. Implicit
promotion rules differ between frameworks and would make the reference
ambiguous.

**Accuracy over speed.** Reductions (matmul, softmax, layernorm) accumulate
in double precision and round once to the output dtype. The reference is then
close to the exactly rounded result, and candidate backends that accumulate
in lower precision show their true error against it. Elementwise `add` and
`multiply` compute in the operand dtype, which is already correctly rounded.

**Non-finite values propagate.** NaN inputs produce NaN outputs. Softmax over
a slice containing NaN, or where `inf - inf` occurs, yields NaN for the whole
slice, matching common frameworks. Non-finite outputs are reported as warning
`AXR-408`, not as an error, because they can be the intended subject of a
test.

**Own random generator.** C++ standard distributions are
implementation-defined, so the same seed could produce different inputs with
libstdc++ and libc++. AIXRay uses xoshiro256** seeded through SplitMix64 and
its own conversion to doubles. One stream per tensor, derived from the seed
and the tensor id, keeps values stable when other tensors change. Values are
generated in logical order, independent of layout. A Python port pins the
algorithm and golden values pin the output.

**Checksums.** Each run reports an FNV-1a 64-bit hash of every tensor's raw
element bytes in logical order. Equal checksums mean bit-identical values;
this is how reproducibility is verified cheaply.

#### Consequences

- The reference is slow for large matmuls. That is acceptable; performance
  measurement of real kernels is a separate concern (Milestone 5).
- Normal-distributed inputs depend on the C library's transcendental
  functions and may differ in the last bit across platforms; uniform and
  constant inputs do not.
- Changing the generator or any kernel's numerics changes checksums and
  requires a release note.

### 0004: Regression verdicts need independent runs

- **Status:** accepted
- **Date:** 2026-11-17

#### Context

The first regression detector compared medians against a noise bound built
from each run's median absolute deviation. Tested on the same binary and
workload, run twice as separate processes, it reported a +21.7% "regression"
beyond noise: each process was internally steady (MAD ≈ 0.02 ms), but
process-to-process medians ranged from 1.90 to 3.18 ms. Within-run noise does
not measure between-run variation.

#### Decision

- With fewer than 3 benchmark files per side, AIXRay reports at most a
  **possible** regression (`AXR-601`, exit 0) and says that run-to-run
  variation cannot be ruled out.
- With 3 or more files per side, the noise bound is 3 × the Welch standard
  error of the run medians (never below the within-run bound). A change above
  the threshold and beyond that bound is a **regression** (`AXR-602`, exit 1).
- `regression` accepts repeated `--baseline` and `--current` options.

#### Consequences

- No false positives from a single noisy pair, at the cost of requiring
  repeated measurements for a definitive answer. This matches the project
  rule not to treat small performance differences as definitive regressions.
- Three runs give a rough variance estimate; the factor 3 keeps the test
  conservative. Users who need tighter decisions should run more.

### 0005: The user interface is a local web app over the CLI

- **Status:** accepted
- **Date:** 2026-11-17

#### Context

AIXRay needed a user-facing interface beyond the CLI. Options: a desktop GUI
toolkit, a hosted web service, or a local web app.

#### Decision

A local web app: a Python standard-library HTTP server (`python -m aixray.ui`)
serving one static page, and calling the `aixray` binary with `--format=json`.

- No new dependencies: Python's standard library on the server, plain
  JavaScript and SVG in the browser.
- One source of truth: every action is an `aixray` command, so the CLI, CI and
  the web app always agree, and each result shows its command.
- Security for a local server: bind to 127.0.0.1, a per-session token in every
  API call, Host-header check against DNS rebinding, arguments built from
  validated fields without a shell, a strict Content-Security-Policy, and no
  plugin loading from the browser.

#### Consequences

- Users need Python and a browser; both are standard on development machines.
- A hosted, multi-user dashboard remains out of scope; the JSON result
  documents are the integration point for one.

