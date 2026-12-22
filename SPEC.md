# AIXRay v0.1 specification

What this version promises. Details live in the linked documents; this page
says what is in scope, what counts as a public interface, and what is not
attempted.

## Purpose

Find out whether an AI workload runs correctly and fast enough on a given
backend, and when it does not, say where and why, with a command that
reproduces it. The workload is a small computation graph described in a JSON
manifest; a trusted CPU reference is compared against a candidate backend.

## Users

Engineers who write or port kernels and backends, and who need a portable,
scriptable check that runs in CI and on a laptop without special hardware.

## In scope

| Capability | Command | Detail |
|---|---|---|
| Validate a manifest and a backend's capabilities | `aixray validate` | [workload-schema.md](docs/workload-schema.md) |
| Execute on one backend, with seeded inputs | `aixray run` | [cli.md](docs/cli.md) |
| Differential test: reference vs candidate, first divergent operation | `aixray compare` | [architecture.md](docs/architecture.md) |
| Fuzz shapes and values; minimize the first failure | `aixray fuzz` | [testing.md](docs/testing.md) |
| Benchmark; detect regressions between independent runs | `aixray benchmark`, `aixray regression` | [benchmarking.md](docs/benchmarking.md) |
| Markdown reports from any result | `aixray report` | [cli.md](docs/cli.md) |
| List backends; load plugins | `aixray backends`, `--plugin` | [backend-api.md](docs/backend-api.md) |
| Local web app over the CLI | `python -m aixray.ui` | [web-app.md](docs/web-app.md) |

Six operations (add, multiply, matmul, relu, softmax, layernorm); f32 and f64
execution; three built-in backends (`cpu` reference, `cpu-fast` candidate,
`mock` with injectable faults). Linux with GCC ≥ 12 or Clang ≥ 16; tested on
x86-64 only.

## Public interfaces

These change only with a version bump and a CHANGELOG entry:

- **Manifest schema 1.0** (`"schema_version": "1.0"`). A new schema version
  is required for any change that rejects or reinterprets an existing manifest.
- **Diagnostic codes**: 69 codes `AXR-0xx`…`AXR-6xx`. Released codes are never
  renumbered, reused or given a different severity ([diagnostic-codes.md](docs/diagnostic-codes.md)).
- **Result formats**: `aixray.validate.v1`, `aixray.run.v1`, `aixray.compare.v1`,
  `aixray.fuzz.v1`, `aixray.benchmark.v1`, `aixray.regression.v1`. Fields may
  be added; existing fields keep their meaning.
- **Exit codes**: 0 success; 1 the command found a problem (invalid workload,
  failed comparison, fuzz failures, regression, or a warning under `--strict`);
  2 usage error or an output file could not be written.
- **Input generation**: a given manifest and seed produce bit-identical inputs
  on every platform (xoshiro256**, mirrored in `python/aixray/rng.py`).
- **Plugin ABI** version 1 (`kPluginAbiVersion`); a plugin built for another
  version is refused with `AXR-411`.

Not public: the C++ library API in `include/aixray/` (it may change in any
0.x release), the CLI's human-readable text output, and the web app's HTTP API.

## Correctness rules

- The `cpu` reference accumulates in double precision and supports any
  strided layout. It is checked against an independent NumPy implementation
  to within 4·eps relative plus 4·eps absolute, where eps is the machine
  epsilon of the tensor's dtype ([ADR 0003](docs/design-decisions/0003-reference-semantics.md)).
- A comparison passes when every element satisfies
  `|candidate − reference| ≤ atol + rtol·|reference|`, with explicit rules for
  NaN and infinity. Tolerances must be finite and non-negative.
- Attribution reports **facts** (measured) separately from **hypotheses**
  (possible causes, not verified).
- A definitive regression verdict needs at least 3 independent runs on each
  side and a change beyond the measured noise ([ADR 0004](docs/design-decisions/0004-regression-statistics.md)).

## Security

- No network access, no telemetry, no secrets.
- The web app listens on 127.0.0.1 only, checks the `Host` header, and
  requires a token generated at start-up; it runs the `aixray` binary with an
  argument list, never through a shell.
- Plugins are native code and run with the user's privileges; load only
  plugins you trust.

## Non-goals for v0.1

Real accelerator backends (CUDA, ROCm), scalars, zero-sized or broadcast-stride
tensors, batched matmul, integer execution, multi-threaded reference kernels,
Windows and macOS. See [ADR 0002](docs/design-decisions/0002-schema-1.0-scope.md)
and [roadmap.md](docs/roadmap.md).
