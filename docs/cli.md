# Command-line reference

```text
aixray <command> [options]
```

Every command accepts `--format=text|json` (default text), `--output=FILE`
(writes the full JSON result; for `report`, the Markdown), `--strict`
(warnings fail the command) and `--plugin=LIB.so` (repeatable).

Exit codes: **0** success · **1** a problem was found (invalid workload, failed
run or comparison, fuzzing failures, a regression, or any warning with
`--strict`) · **2** usage error or an output file could not be written.

Options take `--name=value` or `--name value`.
Numeric values must be the whole argument: `--atol=1e-5` works, while
`--atol=1e-5x`, `--atol=inf` and `--atol=nan` are usage errors (exit 2).
Tolerances and thresholds must be finite and non-negative; counts are whole
numbers with a stated minimum.

## validate

```bash
aixray validate <manifest.json> [--backend=NAME] [fault options]
```

Checks the schema (`AXR-0xx`), tensors (`AXR-1xx`), graph (`AXR-2xx`) and
operation contracts (`AXR-3xx`). With `--backend`, also checks that the
backend can run the workload (`AXR-4xx`). JSON output: `aixray.validate.v1`.

## run

```bash
aixray run <manifest.json> [--backend=cpu] [--output=run.json] [--values] [fault options]
```

Generates the inputs from the manifest seed, executes once, and prints min,
max, mean, NaN/Inf counts and a checksum for every tensor. `--output` writes an
`aixray.run.v1` file with every value (usable by `compare --reference-run`).
`--values` adds values to `--format=json` output on stdout. Warns `AXR-408`
when an output contains NaN or infinity.

## compare

```bash
aixray compare <manifest.json> [--reference=cpu] [--candidate=cpu-fast]
               [--atol=X] [--rtol=X] [--repeat=N] [--save-failure=DIR] [fault options]
aixray compare <manifest.json> --reference-run=a.json --candidate-run=b.json
```

Runs both backends on identical inputs (or loads two saved runs) and compares
every tensor: `|candidate − reference| ≤ atol + rtol·|reference|`, NaN matches
NaN, infinities must match exactly. Reports per-tensor mismatch counts, maximum
absolute and relative errors and the worst element, then **attribution**: the
first operation whose inputs match but whose output does not (`AXR-506`).
`--repeat=N` runs each backend N times and reports nondeterminism (`AXR-505`).
`--save-failure=DIR` writes `manifest.json`, `compare.json`, `report.md` and
`replay.sh` for a failing comparison. JSON: `aixray.compare.v1`.

## fuzz

```bash
aixray fuzz <manifest.json> [--reference=cpu] [--candidate=cpu-fast] [--cases=100] [--seed=0]
            [--max-dim=32] [--no-shapes] [--no-values] [--no-minimize]
            [--atol=X] [--rtol=X] [--save-dir=DIR] [fault options]
```

Generates `--cases` variants of the workload, deterministically from `--seed`:
dimension sizes remapped consistently to boundary or random sizes, inputs set
to edge constants, wide uniforms or large-offset normals, and a new seed per
case. Each variant is validated (invalid ones are counted by code), run on
both backends and compared. The first failure is minimized: fewer operations,
smaller dimensions, simpler values, seed 0, keeping only changes that still
fail the same way. `--save-dir` writes `case-NNNN.json` per failure,
`minimized.json`, `fuzz.json` and `report.md`. JSON: `aixray.fuzz.v1`.

## benchmark

```bash
aixray benchmark <manifest.json> [--backend=cpu] [--warmup=10] [--iterations=100] [--output=b.json] [fault options]
```

Measures cold start (allocation + inputs + first execution), execution time
(`execute()` only, after warm-up), end-to-end time (allocation + inputs +
execution) and memory (tensor bytes, peak RSS). Reports median, mean, min,
max, p10, p90, MAD and coefficient of variation; warns on high variance
(`AXR-605`) and too few iterations (`AXR-606`). JSON: `aixray.benchmark.v1`
with every sample and the environment.

## regression

```bash
aixray regression --baseline=FILE [--baseline=FILE ...] --current=FILE [--current=FILE ...]
                  [--threshold=5] [--noise-factor=3]
```

Compares benchmark files of the same workload (fingerprints must match,
`AXR-604`). With fewer than 3 files per side the strongest verdict is
*possible regression* (`AXR-601`); with 3+ independent runs per side, a change
above the threshold and beyond `noise-factor` between-run standard errors is a
*regression* (`AXR-602`, exit 1). Lists differing conditions (`AXR-603`) and
what to check next. See [benchmarking.md](benchmarking.md). JSON:
`aixray.regression.v1`.

## report

```bash
aixray report <result.json> [--output=report.md] [--format=markdown|json]
```

Renders any AIXRay result file as Markdown with the same sections: summary,
workload, environment, results, detected anomalies, evidence (facts),
possible causes (hypotheses, marked unverified) and reproduction.

## backends

```bash
aixray backends [--plugin=LIB.so ...] [--format=json]
```

Lists every backend with its operations and dtypes, layouts, rank and memory
limits, and whether it is deterministic.

## Fault options (mock backend)

`--inject` selects a fault and implies `--candidate=mock` (compare, fuzz) or
`--backend=mock` (validate, run, benchmark) unless a backend is named.

| Option | Values | Effect |
|---|---|---|
| `--inject` | `none` | Reference kernels, no fault |
| | `perturb` | Multiplies the middle element of the target's output by `1 + magnitude` |
| | `nan` | Sets that element to NaN |
| | `remainder-bug` | Every matmul drops the last product when K is not a multiple of 4 |
| | `fail` | The target operation reports an execution failure |
| | `delay` | Sleeps `delay-us` microseconds in the target operation |
| | `nondeterministic` | Perturbs on every second execution |
| `--target` | operation id | Operation the fault applies to (default: the first in execution order) |
| `--magnitude` | number | Relative error for `perturb`/`nondeterministic` (default 1e-3) |
| `--delay-us` | number | Delay for `delay` (default 1000) |
