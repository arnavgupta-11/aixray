# Roadmap

A milestone is marked done only when it meets its acceptance criteria.

| Milestone | Status |
|---|---|
| 0 Repository foundation | done |
| 1 Workload representation | done |
| 2 CPU execution and contracts | done |
| 3 Differential testing | done |
| 4 Fuzzing and minimization | done |
| 5 Performance diagnostics | done |
| 6 Accelerator extension | plugin interface done; real GPU backend pending hardware |
| 7 Diagnostic reporting | done |
| 8 Stabilization and release | done (v0.1.0) |

## Milestone 0: Repository foundation
- [x] CMake with `dev`, `release`, `asan` presets; Apache-2.0; layout; docs
- [x] CI: GCC and Clang × Debug and Release, warnings as errors; sanitizer job

## Milestone 1: Workload representation
- [x] Tensor, operation and graph models; JSON manifest parser with positions
- [x] Schema validation with stable codes; `aixray validate`

## Milestone 2: CPU execution and contracts
- [x] Contract validator (`AXR-3xx`); backend interface and capability checks (`AXR-4xx`)
- [x] Aligned strided host tensors; reference kernels for six operations
- [x] Platform-independent seeded inputs; execution engine; `aixray run`
- [x] Kernels cross-checked against NumPy within 4·eps (relative and absolute)

## Milestone 3: Differential testing
- [x] Comparator with configurable atol/rtol and NaN/Inf rules (`AXR-5xx`)
- [x] Failure attribution: first divergent operation, facts and hypotheses
- [x] `cpu-fast` candidate and `mock` backend with six injectable faults
- [x] Nondeterminism detection (`--repeat`); comparison of saved run files
- [x] Failing cases saved with manifest, result, report and replay script

## Milestone 4: Fuzzing and minimization
- [x] Deterministic shape and value mutation; invalid configurations classified
- [x] Minimizer: graph pruning, dimension shrinking, value simplification
- [x] Regression fixtures from minimized failures
- [ ] Python Hypothesis strategies on top of the CLI (the C++ fuzzer covers the need today)

## Milestone 5: Performance diagnostics
- [x] Cold start, execution, end-to-end timing; memory; environment metadata
- [x] Noise-aware regression detection across independent runs
- [x] JSON and Markdown reports

## Milestone 6: Accelerator extension
- [x] Backend plugin interface (`dlopen`, ABI version check) and example plugin
- [ ] First real GPU backend (CUDA or ROCm) on accessible hardware
- [ ] Device metadata collection; CPU/GPU comparison on real hardware

## Milestone 7: Diagnostic reporting
- [x] Diagnostic categories, evidence, facts vs hypotheses, reproduction instructions
- [x] Unknown causes reported as unknown

## Milestone 8: Stabilization
- [x] Sanitizer builds, libFuzzer target, CLI error messages, documentation
- [x] Web app; release v0.1.0

## After v0.1.0

- Real accelerator backend; device timing and memory metadata.
- Batched matmul, convolution, reductions; scalars and zero-sized tensors (schema 1.1).
- Cross-compiler differential testing; graph-level minimization across backends.
- MLIR import; execution-trace ingestion for performance attribution.
- Research question: can a unified workload-validation system identify the
  layer responsible for an AI execution failure more accurately and
  reproducibly than testing components independently?
