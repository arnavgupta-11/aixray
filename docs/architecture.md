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
   Contract validator .......... src/validator/               Milestone 2
          |
     Test generator ............ src/fuzzing/, python/        Milestone 4
          |
      Backend API .............. include/aixray/backend.hpp   Milestone 2
      /    |    \
    CPU   Mock   GPU ........... src/backend/{cpu,mock}       Milestones 2, 6
      \    |    /
   Execution engine ............ src/executor/                Milestone 2
          |
  Differential comparator ...... src/comparison/              Milestone 3
          |
  Benchmark / regression ....... src/profiling/               Milestone 5
          |
  Diagnostics and reports ...... src/diagnostics/, reporting  partly implemented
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
| CLI | `src/cli/main.cpp` | `validate`, `version`, `help`. |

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
  standard library. Test-only dependencies (GoogleTest) are fetched by CMake.
- **Modules are added when they have code.** Directories in the planned layout
  are created by the milestone that fills them.

## Exit codes (CLI)

| Code | Meaning |
|---|---|
| 0 | Success. For `validate`: no errors (and no warnings with `--strict`). |
| 1 | The input has error diagnostics (or warnings with `--strict`). |
| 2 | Command-line usage error. |

## Decisions

Recorded in [design-decisions/](design-decisions/).
