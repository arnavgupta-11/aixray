# Diagnostic codes

Every problem AIXRay reports carries a stable code of the form `AXR-NNN`.
Codes are never renumbered or reused once released, so scripts and CI jobs
can match on them. Messages and hints may be reworded between releases;
codes and severities will not change without a release note.

Each diagnostic has a **severity**:

- **error** — the manifest cannot be used. `aixray validate` exits with 1.
- **warning** — the manifest is usable but probably not what you meant.
  `aixray validate --strict` treats warnings as failures.
- **info** — context only. No codes use this severity yet.

A diagnostic also records the JSON Pointer (`at:`) and line/column of the
offending value, plus `expected`, `received` and a `hint` where useful.

## Ranges

| Range | Area | Status |
|---|---|---|
| `AXR-0xx` | Manifest file and document structure | Implemented |
| `AXR-1xx` | Tensor descriptors | Implemented |
| `AXR-2xx` | Operations and graph structure | Implemented |
| `AXR-3xx` | Operation contracts (shape, dtype, layout compatibility) | Reserved — Milestone 2 |
| `AXR-4xx` | Backends (registration, capabilities, execution) | Reserved — Milestone 2/6 |
| `AXR-5xx` | Differential comparison and numerical checks | Reserved — Milestone 3 |
| `AXR-6xx` | Benchmarking and regression analysis | Reserved — Milestone 5 |

## AXR-0xx: manifest structure

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-001` | error | Manifest file cannot be read | The path does not exist, is not a regular file, cannot be read, or is larger than 64 MiB. |
| `AXR-002` | error | Manifest is not valid JSON | Syntax error: trailing comma, comment, unterminated string, leading zero, number out of range, nesting deeper than 128 levels, etc. |
| `AXR-003` | error | Manifest root is not a JSON object | The document is an array, string, number, … |
| `AXR-004` | error | Required field is missing | A required field such as `seed`, `tensors`, or a tensor's `dtype` is absent. |
| `AXR-005` | error | Field has the wrong type | E.g. `"seed": "42"`, a non-integer dimension (`8.5`), or a non-string tensor reference. |
| `AXR-006` | error | Unsupported schema version | `schema_version` is not `"1.0"`. Validation stops here because the rest of the document cannot be interpreted. |
| `AXR-007` | warning | Unknown field | A field the schema does not define. It is ignored. The hint suggests a close match (e.g. `descripton` → `description`). |
| `AXR-008` | error | Duplicate key in object | The same key appears twice in one object. JSON readers disagree on which value wins, so this is rejected. |
| `AXR-009` | error | Invalid field value | A value has the right type but is not allowed: negative or oversized seed, malformed workload name, negative tolerance, duplicate output or backend entry. |
| `AXR-010` | error | Required list is empty | `tensors`, `operations` or a present `outputs` list is empty. |

## AXR-1xx: tensor descriptors

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-101` | error | Invalid tensor id | The id does not match `[A-Za-z_][A-Za-z0-9_.-]{0,127}`. |
| `AXR-102` | error | Duplicate tensor id | Two tensors share an id. |
| `AXR-103` | error | Unsupported tensor rank | The shape has 0 or more than 8 dimensions. |
| `AXR-104` | error | Invalid tensor dimension | A dimension is less than 1. Zero-sized tensors are not supported in schema 1.0. |
| `AXR-105` | error | Unknown data type | `dtype` is not one of `f16`, `bf16`, `f32`, `f64`, `i8`, `i32`, `i64`, `bool`. Common spellings like `float32` get a hint. |
| `AXR-106` | error | Unknown tensor layout | `layout` is not `contiguous` or `strided`. |
| `AXR-107` | error | Strides do not match tensor rank | `strides` has a different length from `shape`. |
| `AXR-108` | error | Invalid stride | A stride is less than 1. Zero (broadcast) and negative strides are not supported in schema 1.0. |
| `AXR-109` | error | Layout and strides disagree | `layout` is `contiguous` but `strides` are not row-major, or `layout` is `strided` but no `strides` are given. |
| `AXR-110` | error | Tensor size overflows 64 bits | The element count, byte size, or storage reachable through the strides does not fit in a signed 64-bit integer. |
| `AXR-111` | warning | Strides may make elements overlap | The strides could map two different indices to the same memory element. The check is conservative: it never misses an overlap, but can flag unusual layouts that do not actually overlap. |

## AXR-2xx: operations and graph

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-201` | error | Invalid operation id | The id does not match the identifier rule above. |
| `AXR-202` | error | Duplicate operation id | Two operations share an id. |
| `AXR-203` | error | Unsupported operation type | `type` is not a schema 1.0 operation. Names are lowercase; `MatMul` gets a hint for `matmul`. |
| `AXR-204` | error | Wrong number of inputs | E.g. `matmul` with one input, or `layernorm` with two. |
| `AXR-205` | error | Wrong number of outputs | Every schema 1.0 operation has exactly one output. |
| `AXR-206` | error | Reference to undeclared tensor | An operation input/output, or an entry in `outputs`, names a tensor that is not declared. The hint suggests a close match. |
| `AXR-207` | error | Tensor written by more than one operation | Two operations write the same tensor. Graphs are single-assignment. |
| `AXR-208` | error | Operation reads and writes the same tensor | In-place updates are not supported in schema 1.0. |
| `AXR-209` | error | Invalid operation attribute | Unknown attribute for the operation type, `axis` out of range for the input's rank, or `epsilon` not positive. |
| `AXR-210` | error | Dependency cycle | Operations cannot be ordered. The message lists every operation that is part of, or depends on, the cycle. |
| `AXR-211` | warning | Tensor is never used | A declared tensor is not read or written by any operation. |
| `AXR-212` | error | Declared output is not produced | An entry in `outputs` is a tensor no operation writes (for example, a graph input). |

Graph checks (`AXR-206` to `AXR-212`) run only when the manifest has no
structural errors, so one mistake does not cascade into many reports.
