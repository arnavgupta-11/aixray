# AIXRay

**Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis in C++ and Python.**

> Understand why your AI workload fails, produces incorrect results, or performs worse than expected.

[![ci](https://github.com/arnavgupta-11/aixray/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavgupta-11/aixray/actions/workflows/ci.yml)
[![sanitizers](https://github.com/arnavgupta-11/aixray/actions/workflows/sanitizer.yml/badge.svg)](https://github.com/arnavgupta-11/aixray/actions/workflows/sanitizer.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

AIXRay takes a small, versioned description of an AI computation graph and:

1. **validates** it before anything runs: schema, graph structure, operation contracts, backend capabilities;
2. **executes** it on a backend with inputs generated deterministically from a seed;
3. **compares** a candidate backend against a trusted CPU reference, tensor by tensor, and names the **first operation where results diverge**;
4. **fuzzes** it: generates shape and value variants, finds failures, and **shrinks them to minimal reproducers**;
5. **benchmarks** it with warm-ups and repeated runs, and flags **regressions only when they exceed the measurement noise**;
6. **reports** every result as JSON and Markdown that separate facts from hypotheses and include the exact command to reproduce.

All of it is available from a CLI and from a **local web app**.

![AIXRay web app: a failed differential test, localized to one operation](docs/images/web-app-compare.png)

## Contents

- [Quick start](#quick-start)
- [The web app](#the-web-app)
- [CLI tour](#cli-tour)
- [How it works](#how-it-works)
- [Supported operations and backends](#supported-operations-and-backends)
- [Tests and quality](#tests-and-quality)
- [Documentation](#documentation)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing, license, citation](#contributing-license-citation)

## Quick start

Requirements: Linux, CMake ≥ 3.21, Ninja, GCC ≥ 12 or Clang ≥ 16, Python ≥ 3.10 (for the web app). The C++ core has no third-party dependencies; GoogleTest is downloaded for the tests.

```bash
git clone https://github.com/arnavgupta-11/aixray.git
cd aixray
cmake --preset release
cmake --build --preset release
ctest --preset release            # optional: the full test suite

./build/release/aixray validate examples/valid/mlp_block.json
./build/release/aixray compare  examples/valid/mlp_block.json
```

## The web app

```bash
cd python && python3 -m aixray.ui         # opens http://127.0.0.1:8765
# or: pip install ./python && aixray-ui
```

Edit a manifest (or load an example) on the left; the computation graph redraws as you type. The tabs on the right **validate**, **run**, **compare**, **fuzz** and **benchmark**:

- diagnostics jump to the offending line;
- comparisons highlight the divergent operation in the graph and list facts separately from hypotheses;
- fuzzing shows the minimized reproducer with an *Open in editor* button;
- benchmarks collect into baseline and current sets for a regression check;
- every result downloads as JSON or a Markdown report.

It asks before replacing unsaved edits or clearing benchmark runs, works from the keyboard (arrow keys move between tabs; Enter on a diagnostic jumps to its line), and fits a phone-width screen.

The server listens on 127.0.0.1 only and requires a per-session token, so other web pages cannot drive it. See [docs/web-app.md](docs/web-app.md).

## Configuration

AIXRay needs no accounts, keys or other secrets, so there is no `.env` file. The web app's access token is generated each time the server starts. Three environment variables are read:

| Variable | Used by | Effect |
|---|---|---|
| `AIXRAY_EXE` | web app, Python tests | Path to the `aixray` binary. The web app uses `--aixray` if given, then `AIXRAY_EXE`, then `aixray` on `PATH`, then `build/*/aixray` |
| `AIXRAY_UI_LOG` | web app | Any non-empty value logs every HTTP request to the console |
| `AIXRAY_CHECK_PRESET` | `scripts/check.sh` | CMake preset to build and test (default `dev`) |

## CLI tour

```text
$ aixray compare examples/valid/mlp_block.json --inject=perturb --target=fc2
examples/valid/mlp_block.json: FAIL  reference 'cpu' vs candidate 'mock'  (atol=1e-05, rtol=1e-04)
  tensor  role          result  mismatches      max abs err   max rel err   worst (reference vs candidate)
  ...
  logits  intermediate  FAIL    1/320           0.000468999   0.001         [16, 0] -0.468982 vs -0.469451
  probs   output        FAIL    1/320           3.38e-05      0.000432      [16, 0] 0.0781327 vs 0.0780989

  attribution: divergence starts at 'fc2' (matmul(H, W2) -> logits)
  facts:
    - operations before 'fc2' in execution order (3) produce results within tolerance
    - the inputs of 'fc2' (H, W2) match the reference within tolerance
    - its output 'logits' differs in 1 of 320 elements
  possible causes (hypotheses, not verified):
    - a single wrong element points to an indexing or boundary error rather than a precision issue
    - matmul: accumulation precision or order (float vs double accumulator)
    ...
```

```text
$ aixray fuzz examples/valid/matmul_relu.json --inject=remainder-bug --cases=200 --seed=42
examples/valid/matmul_relu.json: FAIL  200 cases, reference 'cpu' vs candidate 'mock', seed 42
  passed 110, failed 90, invalid 0, errors 0
  case 1: AXR-501 at 'op1'  [seed 6904877152625194467; dims 4->15, 6->22, 8->18]
  ...
  minimized case 1 in 7 evaluations to 1 operation:
    - kept only the operations needed for 'C' (1 of 2)
    - dimension 22 -> 1
    - dimension 18 -> 1
    - dimension 15 -> 1
    - input 'A' set to all ones
    - input 'B' set to all ones
    - seed -> 0
    tensors: A [1, 1], B [1, 1], C [1, 1]
```

The original workload (K = 8) passes; the fuzzer finds that any K not divisible by 4 fails and shrinks the case to a 1×1 matmul.

```text
$ aixray regression --baseline=a1.json --baseline=a2.json --baseline=a3.json \
                    --current=b1.json --current=b2.json --current=b3.json
Workload: matmul_256
Baseline Median: 2.572 ms  (3 runs)
Current Median:  16.74 ms  (3 runs)

Change: +550.74%   (threshold 5%, noise bound 3.212 ms, beyond noise)
Noise estimate: between-run: standard error of the run medians (3 + 3 runs)

Status: REGRESSION
```

| Command | Purpose |
|---|---|
| `aixray validate <manifest> [--backend=NAME]` | Schema, graph, contracts; optionally backend capabilities |
| `aixray run <manifest> [--backend=NAME] [--output=run.json]` | Execute once; stats, histograms, checksums per tensor |
| `aixray compare <manifest> [--reference=cpu] [--candidate=cpu-fast]` | Differential test with attribution; also `--reference-run/--candidate-run` for saved runs |
| `aixray fuzz <manifest> [--cases=N] [--seed=S] [--save-dir=DIR]` | Generate variants, compare each, minimize the first failure |
| `aixray benchmark <manifest> [--warmup=N] [--iterations=N] [--output=b.json]` | Cold start, execution and end-to-end timing, memory |
| `aixray regression --baseline=F... --current=F...` | Noise-aware regression verdict |
| `aixray report <result.json> [--output=report.md]` | Markdown report for any result file |
| `aixray backends [--plugin=lib.so]` | Backends and their capabilities |

Every command has `--format=json`; exit codes are `0` ok, `1` problem found, `2` usage error. Full reference: [docs/cli.md](docs/cli.md).

## How it works

```text
manifest.json ─► JSON reader ─► manifest parser ─► contract validator ─► capability check
                (positions)     (AXR-0xx..2xx)     (AXR-3xx)             (AXR-4xx)
                                                                              │
               seeded input generator (xoshiro256**, per-tensor streams) ◄────┘
                                        │
                    ┌───────────────────┼────────────────────┐
                    ▼                   ▼                    ▼
              cpu (reference)     cpu-fast (candidate)   mock (fault injection) · plugins
                    └───────────────────┼────────────────────┘
                                        ▼
                    comparator + attribution (AXR-5xx) ─► fuzzer + minimizer
                    benchmark harness + regression (AXR-6xx)
                                        ▼
                         JSON results ─► Markdown reports ─► web app
```

- **Workload manifests** ([schema](docs/workload-schema.md)): tensors (shape, dtype, layout, strides, input initializer) and operations; strict JSON with line/column for every diagnostic.
- **Contracts**: NumPy broadcasting for `add`/`multiply`, `[M,K]×[K,N]` for `matmul`, single-axis `softmax`/`layernorm`, no implicit type promotion, non-overlapping outputs.
- **Reference semantics**: reductions accumulate in double and round once; NaN propagates. An independent NumPy implementation checks the C++ kernels to within 4·eps, relative and absolute, for the tensor's dtype.
- **Attribution**: the first operation (in execution order) whose inputs match the reference but whose output does not. It is reported as a fact; possible causes are listed separately as hypotheses.
- **Reproducibility**: inputs come from the seed and tensor id only, in logical order (layout-independent); checksums identify bit-identical results; every result carries its reproduce command.

## Supported operations and backends

| Operation | Inputs | Notes |
|---|---|---|
| `add`, `multiply` | 2 | NumPy broadcasting |
| `matmul` | 2 | `[M, K] × [K, N] → [M, N]` |
| `relu` | 1 | NaN propagates |
| `softmax` | 1 | `axis` attribute |
| `layernorm` | 1 or 3 (x, gamma, beta) | `axis`, `epsilon` attributes |

| Backend | Kind | Dtypes | Layouts | Purpose |
|---|---|---|---|---|
| `cpu` | reference | f32, f64 | any strides | Trusted results: double accumulation, clear code |
| `cpu-fast` | candidate | f32, f64 | any strides | A realistic optimized kernel set (dtype accumulation, cache-friendly loops, one-pass variance) |
| `mock` | mock | f32 | contiguous | Test backend with fault injection: `perturb`, `nan`, `remainder-bug`, `fail`, `delay`, `nondeterministic`. **Not** evidence of real device compatibility |
| plugins | plugin | any | any | Shared libraries loaded with `--plugin`; see [docs/backend-api.md](docs/backend-api.md) |

The fuzzer already found two real weaknesses in `cpu-fast`, kept as regression fixtures: one-pass layernorm variance loses all precision for inputs with a large mean (catastrophic cancellation), and float accumulation overflows where the double reference does not.

## Tests and quality

One command says whether a change is ready:

```bash
pip install -r python/requirements-dev.txt   # numpy, pytest, ruff, mypy (pinned)
scripts/check.sh                             # format, lint, clang-tidy, types, build (-Werror), all tests
scripts/check.sh --fix                       # apply clang-format and ruff fixes first
scripts/check.sh --browser                   # also drive the web app in headless Chrome
```

It needs clang-format and clang-tidy 18 and Node.js as well. It prints each step and exits 1 if any failed. CI runs this same script.

| Suite | What it checks |
|---|---|
| 117 C++ unit tests (GoogleTest) | JSON reader, tensors, graph, every manifest/contract rule, kernels, RNG golden values, comparator, attribution, fuzzer, minimizer, benchmarks, regression statistics, reports, plugins |
| CLI tests (CTest) | every example and invalid fixture, compare/fuzz/benchmark/regression/report workflows, regression fixtures |
| NumPy cross-check (pytest) | each operation recomputed independently; inputs bit-identical to a Python port of the generator |
| Web app tests (pytest) | every API endpoint, token and Host checks, input validation |
| Web app in Chrome (`--browser`) | edit-loss confirmations, keyboard-only tabs and diagnostics, 375 px layout, WCAG AA text contrast |
| Sanitizers | the whole suite under AddressSanitizer + UndefinedBehaviorSanitizer |
| Fuzzing | JSON reader libFuzzer target; random-graph differential testing |

CI runs `scripts/check.sh` with GCC and Clang in Debug and Release (one job adds `--browser`), plus a sanitizer job and a short libFuzzer job. Actions and GoogleTest are pinned to exact commits. See [docs/testing.md](docs/testing.md).

## Releasing

1. Set the new version in `CMakeLists.txt` (`project(... VERSION x.y.z)`), `python/pyproject.toml` and `CITATION.cff` (also `date-released`).
2. Add a section to `CHANGELOG.md`.
3. Run `scripts/check.sh --browser` and the sanitizer suite (`scripts/run_tests.sh`) on the release commit.
4. Tag it and push the tag: `git tag -a vx.y.z -m "AIXRay x.y.z" && git push origin vx.y.z`.

Pushing a `v*` tag starts `.github/workflows/release.yml`. It builds and tests the Release preset, then publishes a GitHub release with a Linux x86-64 archive (binary, example plugin, Python package, examples, docs). Deleting a published release or tag is possible but breaks anyone who already downloaded it, so check first.

## Documentation

| Document | Contents |
|---|---|
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | Everything about the project in one place |
| [SPEC.md](SPEC.md) | What v0.1 promises: scope, interfaces, non-goals |
| [DECISIONS.md](DECISIONS.md) | Index of design decisions |
| [docs/workload-schema.md](docs/workload-schema.md) | Manifest format, contracts, semantics |
| [docs/cli.md](docs/cli.md) | Every command and option |
| [docs/web-app.md](docs/web-app.md) | The local web app |
| [docs/diagnostic-codes.md](docs/diagnostic-codes.md) | All 69 diagnostic codes |
| [docs/backend-api.md](docs/backend-api.md) | Writing backends and plugins |
| [docs/testing.md](docs/testing.md) | Test suites, fuzzing, sanitizers |
| [docs/benchmarking.md](docs/benchmarking.md) | Measurement and regression methodology |
| [docs/demos.md](docs/demos.md) | The five demonstrations |
| [docs/architecture.md](docs/architecture.md) | Modules and data flow |
| [docs/design-decisions/](docs/design-decisions/) | Why things are the way they are |

## Known limitations

- **No real accelerator backend yet.** The plugin interface is ready; CUDA/ROCm integration needs hardware to test on and is the next milestone.
- Six operations, rank ≤ 8, no scalars, no zero-sized or broadcast-stride tensors, no batched matmul (see [ADR 0002](docs/design-decisions/0002-schema-1.0-scope.md)).
- Backends execute f32/f64 only; integer dtypes validate but do not run.
- The CPU reference is single-threaded and written for accuracy, not speed.
- A definitive regression verdict needs at least 3 independent benchmark runs per side.
- Linux only (GCC/Clang builtins, `dlopen`, `getrusage`).

## Roadmap

v0.1.0 completes the planned milestones 0–5, 7 and 8, and the plugin half of milestone 6. Next: a real GPU backend, batched matmul and more operations, graph-level failure minimization across backends, and MLIR integration. See [docs/roadmap.md](docs/roadmap.md).

## Contributing, license, citation

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report security issues as described in [SECURITY.md](SECURITY.md).

Apache License 2.0 ([LICENSE](LICENSE)). If you use AIXRay in research, please cite it using [CITATION.cff](CITATION.cff).
