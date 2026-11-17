# Roadmap

Planned as 8 phases of about 40 hours each. A milestone is only marked done
when it meets its acceptance criteria.

## Milestone 0: Repository foundation (done)

- [x] CMake build with presets (`dev`, `release`, `asan`)
- [x] GitHub Actions: GCC and Clang, Debug and Release, plus an ASan/UBSan job
- [x] C++ project layout, Apache-2.0 license
- [x] Initial documentation and design decisions

## Milestone 1: Workload representation (in progress)

- [x] Tensor model (dtype, layout, strides, overflow-safe sizes)
- [x] Operation model (6 operations, arity, attributes)
- [x] Graph representation and deterministic topological order
- [x] JSON manifest parser with source positions
- [x] Schema validation with stable diagnostic codes (`AXR-0xx` to `AXR-2xx`)
- [x] `aixray validate` with text and JSON output
- [ ] Shape-generating fixtures for later fuzzing (moves to Milestone 4 if not needed earlier)

## Milestone 2: CPU execution and contracts

- [ ] Operation contracts and validator (`AXR-3xx`): shapes, dtypes, layouts, aliasing
- [ ] Backend interface and capability reporting (`AXR-4xx`)
- [ ] CPU tensor storage and reference kernels: add, multiply, matmul, relu, softmax, layernorm
- [ ] Execution engine
- [ ] `aixray run`

## Milestone 3: Differential testing

- [ ] Reference vs. candidate execution, tolerance comparison (`AXR-5xx`)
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
