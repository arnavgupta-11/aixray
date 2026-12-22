# Changelog

All notable changes are listed here. Versions follow semantic versioning;
diagnostic codes, result formats and the manifest schema are part of the
public interface.

## [0.1.1] - 2026-12-22

Quality release. No change to the manifest schema, diagnostic codes or
result formats; for the same input, every command prints the same output as
0.1.0 except where noted under Fixed.

### Fixed
- `--atol`, `--rtol`, `--threshold` and `--noise-factor` accepted `inf`, so
  `aixray compare --atol=inf` passed any candidate, even a broken one.
  Numeric options must now be finite and unsigned, and the whole argument
  must be a number (exit code 2 otherwise; `-0` was also accepted before).
- Counts larger than an `int` wrapped silently: `aixray fuzz --cases=4294967297`
  ran 1 case. `--cases`, `--iterations`, `--warmup` and `--repeat` now accept
  at most 2147483647 (exit code 2 otherwise). Present since 0.1.0.
- Web app: loading an example, opening a file or opening a fuzz reproducer
  replaced unsaved edits without asking; **Clear** discarded benchmark runs
  without asking. Both now ask first.
- Web app: diagnostics could not be reached from the keyboard; tabs had no
  keyboard navigation or ARIA state; the focus outline was nearly invisible;
  editor line numbers had 2.5:1 contrast; on phone-width screens a tab was
  cut off, the graph left a large blank area and result text was squeezed.

### Changed
- Python ≥ 3.10 is required (3.9 is end-of-life).
- The CLI source is split into one file per command; shared string helpers
  have a single implementation. No behaviour change: the output of 72 CLI
  invocations was compared before and after.

### Added
- `scripts/check.sh`: formatting (clang-format, ruff), lint (ruff,
  clang-tidy), types (mypy --strict), build with warnings as errors, every
  test; `--browser` also tests the web app in headless Chrome. CI runs it.
- `SPEC.md`, `DECISIONS.md`, and README sections on configuration and
  releasing.

### Security
- GitHub Actions and GoogleTest are pinned to commit hashes; Python tools to
  exact versions (`python/requirements-dev.txt`).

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
