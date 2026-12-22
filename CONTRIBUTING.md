# Contributing to AIXRay

## Build and test

Requirements: Linux, CMake ≥ 3.21, Ninja, GCC ≥ 12 or Clang ≥ 16,
clang-format and clang-tidy 18, Node.js, and Python ≥ 3.10 with the tools
in `python/requirements-dev.txt`. GoogleTest is fetched automatically (a
pinned commit) if it is not installed.

Before sending a change, run the same check CI runs:

```bash
pip install -r python/requirements-dev.txt
scripts/check.sh            # add --fix to apply the formatters, --browser to test the web app in Chrome
```

The individual steps, if you need them:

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
- **Web app**: keep it dependency-free; run `python/tests/test_ui_server.py`
  and `scripts/check.sh --browser`. Anything that discards the user's work
  asks first; every control works from the keyboard.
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
-Wold-style-cast` and CI treats warnings as errors. Formatting is
`.clang-format` for C++ and `ruff format` for Python; don't hand-format.
clang-tidy (`.clang-tidy`) must report nothing; if a check is wrong for
this code base, disable it there with a reason rather than in the code.
Python is type-checked with `mypy --strict`.
