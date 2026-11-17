# Changelog

All notable changes are listed here. Versions follow semantic versioning;
diagnostic codes, result formats and the manifest schema are part of the
public interface.

## [0.1.0] - 2026-11-17

First public release.

### Added
- **Workload manifests** (schema 1.0): tensors with dtype, shape, layout,
  element strides and input initializers; six operations (add, multiply,
  matmul, relu, softmax, layernorm); strict JSON with line/column diagnostics.
- **Validation**: 69 stable diagnostic codes across manifest structure,
  tensors, graph, operation contracts, backends, comparison and performance.
- **Backends**: `cpu` reference (double accumulation, any strides), `cpu-fast`
  candidate, `mock` with six injectable faults, plugin loading with an ABI
  check, and an example plugin.
- **Execution**: platform-independent seeded inputs (xoshiro256**), aligned
  strided host tensors, per-tensor statistics and checksums, NaN/Inf detection.
- **Differential testing**: tolerance comparison, NaN/Inf rules, first
  divergent operation with facts and hypotheses, nondeterminism detection,
  comparison of saved runs, saved failure bundles with replay scripts.
- **Fuzzing**: deterministic shape and value mutation, invalid-configuration
  classification, automatic minimization, regression fixtures.
- **Benchmarking**: cold start, execution, end-to-end, memory, environment;
  noise-aware regression verdicts that require independent runs.
- **Reports**: JSON result formats and Markdown reports separating facts from
  hypotheses, with reproduction commands.
- **CLI**: validate, run, compare, fuzz, benchmark, regression, report, backends.
- **Web app**: `python -m aixray.ui`, a local browser interface for every command.
- **Quality**: 117 unit tests, CLI and workflow tests, NumPy cross-check,
  web app tests, ASan/UBSan, libFuzzer target, CI on GCC and Clang.

### Known limitations
- No real GPU backend yet; the plugin interface is ready for one.
- Backends execute f32 and f64 only.
