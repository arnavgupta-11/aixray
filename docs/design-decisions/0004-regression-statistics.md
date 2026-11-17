# 0004: Regression verdicts need independent runs

- **Status:** accepted
- **Date:** 2026-11-17

## Context

The first regression detector compared medians against a noise bound built
from each run's median absolute deviation. Tested on the same binary and
workload, run twice as separate processes, it reported a +21.7% "regression"
beyond noise: each process was internally steady (MAD ≈ 0.02 ms), but
process-to-process medians ranged from 1.90 to 3.18 ms. Within-run noise does
not measure between-run variation.

## Decision

- With fewer than 3 benchmark files per side, AIXRay reports at most a
  **possible** regression (`AXR-601`, exit 0) and says that run-to-run
  variation cannot be ruled out.
- With 3 or more files per side, the noise bound is 3 × the Welch standard
  error of the run medians (never below the within-run bound). A change above
  the threshold and beyond that bound is a **regression** (`AXR-602`, exit 1).
- `regression` accepts repeated `--baseline` and `--current` options.

## Consequences

- No false positives from a single noisy pair, at the cost of requiring
  repeated measurements for a definitive answer. This matches the project
  rule not to treat small performance differences as definitive regressions.
- Three runs give a rough variance estimate; the factor 3 keeps the test
  conservative. Users who need tighter decisions should run more.
