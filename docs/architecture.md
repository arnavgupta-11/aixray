# Architecture

AIXRay is a C++20 core library (`aixray_core`) with a thin command-line front
end (`aixray`). Python tooling for property-based generation, orchestration
and report analysis will sit on top of the CLI and, later, optional bindings.

## Pipeline

```text
  Workload manifest (JSON)
          |
     JSON reader ............... src/core/json.cpp            implemented
          |
   Manifest parser ............. src/parser/                  implemented
   (structure + graph checks)
          |
   Contract validator .......... src/validator/               implemented
          |
   Input generation ............ src/core/random.cpp          implemented (seeded)
     Test generator ............ src/fuzzing/, python/        Milestone 4
          |
      Backend API .............. include/aixray/backend.hpp   implemented
      /    |    \
    CPU   Mock   GPU ........... src/backend/cpu              CPU implemented; mock M3, GPU M6
      \    |    /
   Execution engine ............ src/executor/                implemented
          |
  Differential comparator ...... src/comparison/              Milestone 3
          |
  Benchmark / regression ....... src/profiling/               Milestone 5
          |
  Diagnostics and reports ...... src/diagnostics/, src/reporting/  run reports implemented
```

## Modules that exist today

| Module | Files | Responsibility |
|---|---|---|
| JSON reader | `include/aixray/json.hpp`, `src/core/json.cpp` | Strict RFC 8259 parser. Every value keeps its line and column; integers keep their exact lexeme so 64-bit seeds survive. Nesting depth is capped at 128. |
| Tensor model | `include/aixray/tensor.hpp`, `src/core/tensor.cpp` | `DType`, `Layout`, `TensorDescriptor`; overflow-checked element count and storage extent; row-major and overlap checks. Strides are in elements. |
| Operation model | `include/aixray/operation.hpp`, `src/core/operation.cpp` | `OpType`, arity table, allowed attributes, defaults. |
| Graph analysis | `include/aixray/graph.hpp`, `src/core/graph.cpp` | Deterministic topological order (Kahn's algorithm with a min-heap on declaration index), cycle detection, graph inputs and outputs. |
| Workload | `include/aixray/workload.hpp` | Validated, immutable description of one workload. |
| Manifest parser | `include/aixray/manifest.hpp`, `src/parser/manifest_parser.cpp` | Schema 1.0 rules. Structural phase collects every independent error; graph phase runs only on a structurally clean manifest so errors do not cascade. |
| Diagnostics | `include/aixray/diagnostics.hpp`, `src/diagnostics/diagnostics.cpp` | Stable codes, severities, JSON Pointer + line/column locations, expected/received/hint, text and JSON rendering. |
| Contract validator | `include/aixray/contract.hpp`, `src/validator/contract_validator.cpp` | Backend-independent operand rules (`AXR-3xx`): dtypes, broadcasting, matmul shapes, layernorm parameters, output overlap. |
| Host tensors | `include/aixray/host_tensor.hpp`, `src/core/host_tensor.cpp` | 64-byte-aligned storage sized for the strides; logical (row-major) value access for any layout. |
| Input generation | `include/aixray/random.hpp`, `src/core/random.cpp` | xoshiro256** with per-tensor streams; uniform, normal and constant initializers. |
| Backend API | `include/aixray/backend.hpp`, `src/backend/backend.cpp` | `Backend`, `BackendCapabilities`, registry, capability checks (`AXR-402`–`AXR-409`). See [backend-api.md](backend-api.md). |
| CPU backend | `include/aixray/cpu_kernels.hpp`, `src/backend/cpu/cpu_backend.cpp` | Reference kernels for all six operations, f32/f64, any strides, double accumulation. |
| Execution engine | `include/aixray/execution.hpp`, `src/executor/execution_engine.cpp` | Validation → allocation → input generation → execute → output health check; per-tensor statistics and checksums. |
| Run reports | `include/aixray/run_report.hpp`, `src/reporting/run_report.cpp` | `aixray.run.v1` JSON: workload, backend, environment, timing, diagnostics, per-tensor stats and values. |
| Environment | `include/aixray/environment.hpp`, `src/core/environment.cpp` | Compiler, build type, OS, CPU model, thread count. |
| CLI | `src/cli/main.cpp` | `validate`, `run`, `backends`, `version`, `help`. |
| Python tooling | `python/aixray/` | NumPy reference for every operation and a port of the input generator, used to cross-check the C++ backend. |

## Design rules

- **Validation never throws for bad input.** Every user-facing problem is a
  `Diagnostic` with a stable code. Exceptions are reserved for programming
  errors.
- **Facts, not guesses.** Diagnostics state what was expected and what was
  found. Hints are labelled as hints. Later diagnostic layers must report
  "unknown" rather than invent a root cause.
- **Deterministic output.** The same manifest always yields the same
  diagnostics in the same order and the same execution order.
- **No hidden dependencies in the core.** The core library uses only the C++
  standard library. Test-only dependencies (GoogleTest; NumPy and pytest for
  the cross-check) are optional at build time.
- **Validate before executing.** A backend never sees a workload that failed
  manifest, contract or capability checks.
- **Modules are added when they have code.** Directories in the planned layout
  are created by the milestone that fills them.

## Exit codes (CLI)

| Code | Meaning |
|---|---|
| 0 | Success. For `validate`: no errors (and no warnings with `--strict`). |
| 1 | The input has error diagnostics (or warnings with `--strict`), or execution failed. |
| 2 | Command-line usage error, or an output file could not be written. |

## Decisions

Recorded in [design-decisions/](design-decisions/).
