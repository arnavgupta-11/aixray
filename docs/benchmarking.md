# Benchmarking and regression detection

## What is measured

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

## Why one run per side is not enough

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

## Comparability

- Files must describe the same workload: equal fingerprints (tensors and
  operations; name and seed excluded). Otherwise `AXR-604`, not comparable.
- Differences in backend, compiler, build type, CPU, OS or AIXRay version are
  listed as facts (`AXR-603`): the change may come from them.
- The report recommends what to check next: build configuration, compiler and
  runtime versions, input dimensions, memory, and repeating under controlled
  conditions. These are recommendations, not conclusions.

## Recommended procedure

```bash
for i in 1 2 3; do aixray benchmark w.json --iterations=100 --output=base$i.json; done
# change the code, rebuild
for i in 1 2 3; do aixray benchmark w.json --iterations=100 --output=cur$i.json; done
aixray regression --baseline=base1.json --baseline=base2.json --baseline=base3.json \
                  --current=cur1.json --current=cur2.json --current=cur3.json
```

`scripts/run_benchmarks.sh` does this for every example. Use a Release
build, an otherwise idle machine, and the same power settings for both sides.
