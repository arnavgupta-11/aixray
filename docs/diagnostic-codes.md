# Diagnostic codes

Every problem AIXRay reports carries a stable code of the form `AXR-NNN`.
Codes are never renumbered or reused once released, so scripts and CI jobs
can match on them. Messages and hints may be reworded between releases;
codes and severities will not change without a release note.

Each diagnostic has a **severity**:

- **error** — the manifest cannot be used. `aixray validate` exits with 1.
- **warning** — the manifest is usable but probably not what you meant.
  `aixray validate --strict` treats warnings as failures.
- **info** — context: a finding that is neither good nor bad by itself
  (where a divergence starts, a measured improvement).

`aixray run` exits with 1 when any error is reported, including execution
failures.

A diagnostic also records the JSON Pointer (`at:`) and line/column of the
offending value, plus `expected`, `received` and a `hint` where useful.

## Ranges

| Range | Area | Status |
|---|---|---|
| `AXR-0xx` | Manifest file and document structure | Implemented |
| `AXR-1xx` | Tensor descriptors | Implemented |
| `AXR-2xx` | Operations and graph structure | Implemented |
| `AXR-3xx` | Operation contracts (shape, dtype, layout compatibility) | Implemented |
| `AXR-4xx` | Backends and execution (capabilities, failures, output health) | Implemented |
| `AXR-5xx` | Differential comparison and attribution | Implemented |
| `AXR-6xx` | Benchmarking and regression analysis | Implemented |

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
| `AXR-112` | error | Invalid input initializer | `init` has an unknown `distribution`, a parameter that distribution does not take, a non-numeric parameter, `low >= high` for uniform, or `std <= 0` for normal. |
| `AXR-113` | warning | Initializer on a computed tensor is ignored | A tensor written by an operation has an `init`. Only graph inputs are initialized. |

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

## AXR-3xx: operation contracts

Contracts are backend-independent rules about an operation's operands. They
are checked by `aixray validate` and before every `aixray run`, after the
manifest itself is valid. Each diagnostic points at the operation.

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-301` | error | Operand data types differ | The inputs and output of one operation do not all have the same dtype. There is no implicit type promotion. |
| `AXR-302` | error | Data type not valid for operation | `bool` for any operation, or a non-floating dtype for `softmax` or `layernorm`. |
| `AXR-303` | error | Output shape does not match operation result | The declared output shape differs from the shape the operation produces (the broadcast shape, `[M, N]` for matmul, or the input shape). |
| `AXR-304` | error | Operand shapes cannot be broadcast | `add`/`multiply` inputs are not compatible under NumPy broadcasting: right-aligned dimensions must be equal or 1. |
| `AXR-305` | error | Operand rank not valid for operation | A `matmul` input is not 2-dimensional. |
| `AXR-306` | error | MatMul inner dimensions differ | `[M, K] x [K', N]` with `K != K'`. |
| `AXR-307` | error | Normalization parameter has the wrong shape | A `layernorm` gamma or beta is not 1-D with the size of the normalized axis. |
| `AXR-308` | error | Output tensor strides may overlap | An operation writes a tensor whose strides may alias elements. Overlapping views are only allowed as inputs (see `AXR-111`). |

## AXR-4xx: backends and execution

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-401` | error | Unknown backend | `--backend` names a backend that is not compiled into this build. `aixray backends` lists them. |
| `AXR-402` | error | Operation not supported by backend | The backend does not implement an operation type used by the workload. |
| `AXR-403` | error | Data type not supported by backend | The backend implements the operation, but not for this dtype. The CPU reference backend supports `f32` and `f64`. |
| `AXR-404` | error | Layout not supported by backend | The backend requires contiguous tensors and a tensor is strided. |
| `AXR-405` | error | Backend excluded by workload requirements | The manifest's `requirements.backends` does not include the selected backend. |
| `AXR-406` | error | Backend execution failed | The backend reported a failure or threw while executing. The message names the operation when known. This is a backend fault, not a manifest error. |
| `AXR-407` | error | Workload exceeds backend memory limit | One tensor, or all tensors together, need more memory than the backend allows. |
| `AXR-408` | warning | Output contains NaN or infinity | After a successful run, an output tensor has non-finite values. Counts are in the message; inspect intermediates with `--output`. |
| `AXR-409` | error | Tensor rank not supported by backend | A tensor's rank exceeds the backend's maximum. |
| `AXR-410` | error | Invalid backend option | A backend rejected its options: an unknown fault name, a non-numeric magnitude, or options given to a backend that takes none (`cpu`, `cpu-fast`). |
| `AXR-411` | error | Backend plugin could not be loaded | `--plugin` names a file that cannot be opened, lacks the required exported functions, reports an empty name, or was built for a different plugin ABI version. |

## AXR-5xx: differential comparison

Produced by `aixray compare` and `aixray fuzz`. An element matches when both
values are NaN, both are the same infinity, or both are finite and
`|candidate − reference| ≤ atol + rtol · |reference|`.

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-501` | error | Values differ beyond tolerance | Finite values of a computed tensor violate the tolerance. The message gives the count, the worst element's index and both values; `expected` states the rule, `received` the largest absolute and relative errors. |
| `AXR-502` | error | NaN or infinity differs from reference | An element is NaN or infinite in one run but not the other (or the infinities have different signs). |
| `AXR-503` | error | Runs used different inputs | An input tensor differs between the runs, so the outputs cannot be compared. Typically two run files from different seeds or manifests. |
| `AXR-504` | error | Runs are not comparable | A run file does not match the manifest: a tensor is missing, or its shape, dtype or value count differs. |
| `AXR-505` | error | Repeated runs gave different results | With `--repeat=N`, a backend produced different bits for the same inputs. The hint distinguishes backends that declare themselves deterministic. |
| `AXR-506` | info | First divergent operation | Attribution: this operation's inputs match the reference but its output does not. This is a fact about where the difference starts, not about why. |
| `AXR-507` | error | Result file cannot be used | A run or benchmark file cannot be read, is not JSON, has the wrong `format`, or records a failed run. |
| `AXR-508` | info | Divergence could not be localized | The first divergent operation's inputs already differ, so the origin cannot be identified from the comparison. |

## AXR-6xx: benchmarking and regression analysis

| Code | Severity | Title | Reported when |
|---|---|---|---|
| `AXR-601` | warning | Possible performance regression | The median slowed down by at least the threshold, but either fewer than 3 independent runs per side were given (so run-to-run variation cannot be ruled out) or the change is within the measured noise. |
| `AXR-602` | error | Performance regression | The median slowed down by at least the threshold, the change exceeds `noise-factor` × the between-run standard error, and each side has at least 3 independent runs. |
| `AXR-603` | warning | Measurement conditions differ | Backend, compiler, build type, CPU, OS or AIXRay version differ between baseline and current. The timing change may come from that difference. |
| `AXR-604` | error | Benchmarks measure different workloads | The workload fingerprints (tensors and operations, ignoring name and seed) differ. |
| `AXR-605` | warning | High timing variance | The coefficient of variation of the measured iterations exceeds 10%. |
| `AXR-606` | warning | Too few measured iterations | Fewer than 10 measured iterations. |
| `AXR-607` | info | Performance improvement | The median sped up by at least the threshold, beyond the between-run noise, with at least 3 runs per side. |

Graph checks (`AXR-206` to `AXR-212`) run only when the manifest has no
structural errors, so one mistake does not cascade into many reports.
