# Roadmap

Planned as 8 phases of about 40 hours each. A milestone is only marked done
when it meets its acceptance criteria.

## Milestone 0: Repository foundation (done)

- [x] CMake build with presets (`dev`, `release`, `asan`)
- [x] GitHub Actions: GCC and Clang, Debug and Release, plus an ASan/UBSan job
- [x] C++ project layout, Apache-2.0 license
- [x] Initial documentation and design decisions

## Milestone 1: Workload representation (done)

- [x] Tensor model (dtype, layout, strides, overflow-safe sizes)
- [x] Operation model (6 operations, arity, attributes)
- [x] Graph representation and deterministic topological order
- [x] JSON manifest parser with source positions
- [x] Schema validation with stable diagnostic codes (`AXR-0xx` to `AXR-2xx`)
- [x] `aixray validate` with text and JSON output

## Milestone 2: CPU execution and contracts (done)

- [x] Operation contracts and validator (`AXR-3xx`): dtypes, broadcasting, matmul shapes, layernorm parameters, output aliasing
- [x] Backend interface, registry and capability checks (`AXR-4xx`)
- [x] CPU tensor storage (aligned, strided) and reference kernels: add, multiply, matmul, relu, softmax, layernorm
- [x] Deterministic, platform-independent input generation (`init`: uniform, normal, constant)
- [x] Execution engine with per-tensor statistics, checksums and NaN/Inf detection
- [x] `aixray run` (text, JSON, `--output` with all values), `aixray backends`, `validate --backend`
- [x] Environment metadata in run reports
- [x] Kernels cross-checked against NumPy, including 300 random graphs under ASan/UBSan

Acceptance criteria: operations match trusted reference calculations (NumPy,
≤ 4 ulp per operation); invalid contracts are rejected; unit tests pass;
memory is managed safely (RAII, sanitizer builds clean).

## Milestone 3: Differential testing

- [ ] Reference vs. candidate execution, tolerance comparison (`AXR-5xx`), reading `aixray.run.v1` files
- [ ] NaN/Inf handling, error magnitudes, saved failing inputs
- [ ] `aixray compare`, mock backend with failure injection

## Milestone 4: Fuzzing and minimization

- [ ] Property-based generation (Python + Hypothesis) and edge cases
- [ ] Deterministic replay, failure reduction, regression fixtures

## Milestone 5: Performance diagnostics

- [ ] Benchmark harness, environment metadata, baseline comparison (`AXR-6xx`)
- [ ] Markdown and JSON reports

## Milestone 6: Accelerator extension

- [ ] Backend plugin interface, one real accelerator backend, CPU/GPU comparison

## Release plan

| Version | Content |
|---|---|
| v0.1.0 | CPU workload validation and differential testing |
| v0.2.0 | Property-based fuzzing and failure minimization |
| v0.3.0 | Benchmarking and regression analysis |
| v0.4.0 | Mock accelerator and backend plugin API |
| v0.5.0 | First real accelerator integration |
| v1.0.0 | Stable schema, backend API, documentation and test suite |
