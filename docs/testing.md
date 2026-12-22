# Testing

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

## Suites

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

## Sanitizers

`AIXRAY_SANITIZE=address,undefined` (the `asan` preset) builds everything with
AddressSanitizer and UndefinedBehaviorSanitizer, `-fno-sanitize-recover=all`.
The whole suite, including the Python tests that call the binary, runs this
way in CI.

## Fuzzing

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

## Verification results for v0.1.0

| Check | Result |
|---|---|
| GCC 13 Debug, `-Werror` | 37/37 CTest entries, 117/117 unit tests |
| Clang 18 Release, `-Werror` | 37/37 |
| GCC ASan + UBSan | 37/37, no reports |
| Python (NumPy cross-check + web app) | 16/16 |
| Random graphs vs NumPy under ASan | 300 graphs, 783 operations, 0 mismatches |
| Mutated manifests under ASan | 1,500 cases, 0 crashes |
| Web app in headless Chrome | all five tabs and the regression check, 0 console errors |

## Adding tests

- A new diagnostic: unit test + `examples/invalid/AXR-NNN_<what>.json` +
  a row in `docs/diagnostic-codes.md` (a unit test fails without it).
- A new kernel or numerical change: keep `python/tests/test_cpu_reference.py`
  passing; add a generated workload there if it exercises a new path.
- A bug found by fuzzing: save the minimized manifest in `tests/regression/`
  and add a `regression.*` test in `tests/CMakeLists.txt`.

## Verification results for v0.1.1

| Check | Result |
|---|---|
| `scripts/check.sh --browser` (GCC 13 Debug, `-Werror`) | all steps pass: clang-format, ruff, mypy, clang-tidy (0 findings), 47/47 CTest, 30/30 browser checks |
| Clang 18 Release, `-Werror` | 47/47 |
| GCC ASan + UBSan | 47/47, no reports |
| CLI output before vs after the refactor | identical for 72 commands (timings excepted); an independent review repeated this with 160+ commands |
| `check.sh` negative tests | fails on a planted format error, type error, failing test and clang-tidy finding |
