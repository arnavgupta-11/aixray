#!/usr/bin/env bash
# The one command that says whether a change is ready: formatting, lint,
# static analysis, type checks, build with warnings as errors, and every test.
# CI runs exactly this script.
#
#   scripts/check.sh          check everything
#   scripts/check.sh --fix      apply clang-format, ruff format and ruff's safe fixes first
#   scripts/check.sh --browser  also run the web app in headless Chrome (python/tests/e2e_ui.py;
#                               needs Google Chrome and the playwright Python package)
#
# Environment:
#   AIXRAY_CHECK_PRESET   CMake preset to build and test (default: dev)
#
# Needs: cmake >= 3.21, ninja, a C++20 compiler, clang-format and clang-tidy
# (version 18), node, and the Python tools in python/requirements-dev.txt.
set -uo pipefail
cd "$(dirname "$0")/.."

fix=0
browser=0
for arg in "$@"; do
  case "$arg" in
    --fix) fix=1 ;;
    --browser) browser=1 ;;
    -h | --help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "check.sh: unknown argument '$arg' (try --help)" >&2; exit 2 ;;
  esac
done
preset="${AIXRAY_CHECK_PRESET:-dev}"

failed=()
step() {
  local name="$1"
  shift
  echo "==> $name"
  if "$@"; then
    echo "    ok"
  else
    echo "    FAILED: $name"
    failed+=("$name")
  fi
}

require() {
  local missing=0
  for tool in "$@"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "check.sh: '$tool' is not installed" >&2
      missing=1
    fi
  done
  return "$missing"
}
require cmake ninja clang-format clang-tidy node ruff mypy python3 || exit 2
if ! python3 -c 'import numpy, pytest' 2>/dev/null; then
  # Without them CMake silently skips the NumPy cross-check, so refuse instead.
  echo "check.sh: python3 needs numpy and pytest (pip install -r python/requirements-dev.txt)" >&2
  exit 2
fi

mapfile -d '' cxx_files < <(git ls-files -z '*.cpp' '*.hpp')

if [[ "$fix" == 1 ]]; then
  clang-format -i "${cxx_files[@]}"
  (cd python && ruff check --fix --quiet . ; ruff format --quiet .)
fi

step "clang-format" clang-format --dry-run --Werror "${cxx_files[@]}"
step "ruff check" bash -c 'cd python && ruff check .'
step "ruff format" bash -c 'cd python && ruff format --check .'
step "mypy (package, strict)" bash -c 'cd python && mypy aixray'
step "mypy (tests)" bash -c 'cd python && mypy --allow-untyped-defs --allow-untyped-calls --allow-incomplete-defs \
  --check-untyped-defs tests'
step "node --check" node --check python/aixray/ui/static/app.js

step "configure ($preset)" cmake --preset "$preset" -DAIXRAY_WARNINGS_AS_ERRORS=ON
step "build ($preset)" cmake --build --preset "$preset"

tidy() {
  local db="build/$preset" out status
  [[ -f "$db/compile_commands.json" ]] || { echo "no $db/compile_commands.json"; return 1; }
  # Fails on any finding (WarningsAsErrors makes clang-tidy exit non-zero) and
  # on any crash or "Error while processing"; both are printed.
  out=$(git ls-files -z 'src/*.cpp' | xargs -0 -P "$(nproc)" -n 4 clang-tidy -p "$db" --quiet 2>&1)
  status=$?
  if ((status != 0)) || grep -qE 'error:|warning:|Error while processing' <<<"$out"; then
    grep -E 'error:|warning:|Error while processing|^Error' <<<"$out" || echo "$out" | tail -20
    return 1
  fi
}
step "clang-tidy" tidy
step "tests ($preset)" ctest --preset "$preset"
if [[ "$browser" == 1 ]]; then
  step "web app in Chrome" python3 python/tests/e2e_ui.py --aixray "build/$preset/aixray"
fi

echo
if ((${#failed[@]})); then
  echo "check.sh: ${#failed[@]} step(s) failed: ${failed[*]}"
  exit 1
fi
echo "check.sh: all checks passed"
