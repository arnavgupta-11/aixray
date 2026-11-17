# Contributing to AIXRay

## Build and test

Requirements: Linux, CMake ≥ 3.21, Ninja, and GCC ≥ 12 or Clang ≥ 16.
GoogleTest is fetched automatically if it is not installed. The NumPy
cross-check test runs when Python 3 with `numpy` and `pytest` is available
(`pip install numpy pytest`).

```bash
cmake --preset dev          # Debug, warnings as errors
cmake --build --preset dev
ctest --preset dev

cmake --preset asan         # AddressSanitizer + UndefinedBehaviorSanitizer
cmake --build --preset asan
ctest --preset asan
```

## Rules for changes

- **Tests come with the change.** New validation rules need a unit test, and
  a fixture in `examples/invalid/` named `AXR-NNN_<description>.json` if the
  rule is user-facing. CTest runs every fixture through the CLI.
- **Diagnostic codes are stable.** Never renumber, reuse, or change the
  severity of a released code. Add new codes at the end of their range, add
  them to `codes::all()`, and document them in `docs/diagnostic-codes.md`. A
  unit test fails if a code is undocumented.
- **Bugs found by fuzzing**: save the minimized manifest in
  `tests/regression/` and add a `regression.*` test.
- **Web app**: keep it dependency-free; run `python/tests/test_ui_server.py`.
- **Kernel changes** must keep `python/tests/test_cpu_reference.py` passing.
  Numerical changes alter checksums and need a release note.
- **Schema changes** need an update to `docs/workload-schema.md` and, if they
  restrict or reinterpret existing manifests, a new `schema_version`.
- **Design decisions** that are hard to reverse get a short record in
  `docs/design-decisions/`.
- Keep the core library free of third-party runtime dependencies.
- Don't add empty modules or placeholder directories.

## Style

C++20, 2-space indentation, 120-column lines. Names: `snake_case` for
functions and variables, `PascalCase` for types, `kPascalCase` for constants.
The build uses `-Wall -Wextra -Wpedantic -Wshadow -Wconversion
-Wold-style-cast` and CI treats warnings as errors.
