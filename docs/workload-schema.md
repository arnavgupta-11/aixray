# Workload manifest schema 1.0

A workload manifest is a strict JSON document (RFC 8259: no comments, no
trailing commas) that describes a small computation graph: the tensors it
uses, the operations that connect them, and how results should be checked.

`aixray validate <manifest.json>` checks a manifest against this document.
`aixray run <manifest.json>` executes it. Every rule below maps to a
diagnostic code in
[diagnostic-codes.md](diagnostic-codes.md).

## Example

```json
{
  "schema_version": "1.0",
  "name": "matmul_relu_example",
  "seed": 42,
  "tensors": [
    { "id": "A", "shape": [4, 8], "dtype": "f32" },
    { "id": "B", "shape": [8, 6], "dtype": "f32" },
    { "id": "C", "shape": [4, 6], "dtype": "f32" },
    { "id": "D", "shape": [4, 6], "dtype": "f32" }
  ],
  "operations": [
    { "id": "op1", "type": "matmul", "inputs": ["A", "B"], "outputs": ["C"] },
    { "id": "op2", "type": "relu",   "inputs": ["C"],      "outputs": ["D"] }
  ],
  "checks": { "atol": 0.00001, "rtol": 0.0001 }
}
```

More examples: [`examples/valid/`](../examples/valid). Every file in
[`examples/invalid/`](../examples/invalid) is named after the diagnostic it
triggers.

## Top-level fields

| Field | Type | Required | Default | Rules |
|---|---|---|---|---|
| `schema_version` | string | yes | — | Must be `"1.0"`. Checked first; nothing else is read if it is wrong (`AXR-006`). |
| `name` | string | yes | — | Identifier (see below). Used in reports and file names. |
| `description` | string | no | `""` | Free text. |
| `seed` | integer | yes | — | 0 to 2^64−1. Seeds all random input generation so runs are reproducible. Required on purpose: a workload without a recorded seed cannot be replayed. |
| `tensors` | array | yes | — | At least one [tensor](#tensors). |
| `operations` | array | yes | — | At least one [operation](#operations). |
| `outputs` | array of strings | no | inferred | Tensor ids whose values are the workload's results. If omitted, every tensor that is written but never read is an output. Each entry must be written by some operation (`AXR-212`). |
| `checks` | object | no | see below | Numerical comparison tolerances. |
| `requirements` | object | no | none | Execution requirements. |

Unknown fields produce warning `AXR-007` and are ignored. Duplicate keys in
any object are an error (`AXR-008`).

**Identifiers** (workload `name`, tensor and operation `id`, backend names)
match `[A-Za-z_][A-Za-z0-9_.-]{0,127}`: a letter or underscore, then letters,
digits, `_`, `.` or `-`, at most 128 characters in total.

## Tensors

| Field | Type | Required | Default | Rules |
|---|---|---|---|---|
| `id` | string | yes | — | Identifier, unique among tensors. |
| `shape` | array of integers | yes | — | Rank 1 to 8; every dimension ≥ 1. |
| `dtype` | string | yes | — | One of `f16`, `bf16`, `f32`, `f64`, `i8`, `i32`, `i64`, `bool`. |
| `layout` | string | no | `"contiguous"` | `"contiguous"` or `"strided"`. |
| `strides` | array of integers | see rules | row-major | Measured in **elements**, not bytes. One per dimension, each ≥ 1. |
| `init` | object | no | uniform [−1, 1) | How a graph input is filled. See [Input values](#input-values). |

Layout and strides:

- `"contiguous"` means row-major (C order). `strides` may be omitted; if
  given, it must equal the row-major strides (`AXR-109`). Strides of size-1
  dimensions are ignored in this comparison because they never affect
  addressing.
- `"strided"` requires explicit `strides` (`AXR-109`). Use it for transposed
  views (`shape [8, 4]`, `strides [1, 8]`), padded rows (`shape [4, 8]`,
  `strides [10, 1]`) and similar.
- If strides could make two indices address the same element, AIXRay warns
  (`AXR-111`). Overlapping views are only safe as read-only inputs.
- Element count, byte size and the storage reachable through the strides
  must fit in a signed 64-bit integer (`AXR-110`).

The parser accepts every dtype listed above. Whether a backend can execute a
given dtype is a backend capability (`AXR-403`). The CPU reference backend
supports `f32` and `f64`; `aixray backends` lists what each backend supports.

### Input values

Tensors that are read but never written are the workload's inputs. Their
values are generated from the workload `seed` when it runs:

| `init` | Parameters | Values |
|---|---|---|
| `{"distribution": "uniform", "low": -1, "high": 1}` | `low < high` | Uniform in `[low, high)`. The default. |
| `{"distribution": "normal", "mean": 0, "std": 1}` | `std > 0` | Normal, via Box-Muller. |
| `{"distribution": "constant", "value": 0.5}` | | Every element equals `value`. |

Missing parameters take the defaults shown. Generation is deterministic and
platform-independent:

- Each tensor has its own random stream derived from the workload `seed` and
  the tensor `id` (xoshiro256** seeded through SplitMix64), so adding,
  removing or reordering other tensors does not change its values.
- Values are generated in **logical row-major order** and then stored through
  the tensor's strides. The same tensor gets the same values whatever its
  layout, which makes layouts directly comparable.
- Values are computed in double precision and rounded to the tensor's dtype.
  Uniform and constant values are bit-identical on every platform. Normal
  values use the C library's `log`, `sqrt` and `cos` and may differ in the
  last bit between C libraries.

`python/aixray/rng.py` is an independent Python implementation of the same
generator, and the test suite checks that both produce identical values.

`init` on a tensor that an operation writes is ignored with warning `AXR-113`.

## Operations

| Field | Type | Required | Rules |
|---|---|---|---|
| `id` | string | yes | Identifier, unique among operations. |
| `type` | string | yes | One of the types below (lowercase). |
| `inputs` | array of strings | yes | Declared tensor ids, count per the table below. |
| `outputs` | array of strings | yes | Declared tensor ids, exactly one. |
| `attributes` | object | no | Only the attributes listed for the type. |

| Type | Inputs | Outputs | Attributes |
|---|---|---|---|
| `add` | 2 (a, b) | 1 | — |
| `multiply` | 2 (a, b) | 1 | — |
| `matmul` | 2 (a, b) | 1 | — |
| `relu` | 1 | 1 | — |
| `softmax` | 1 | 1 | `axis` (integer, default −1) |
| `layernorm` | 1 (x) or 3 (x, gamma, beta) | 1 | `axis` (integer, default −1), `epsilon` (number > 0, default 1e-5) |

`axis` counts from 0; negative values count from the last dimension. It must
be in `[-rank, rank)` of the first input (`AXR-209`).

Graph rules:

- Every referenced tensor must be declared (`AXR-206`).
- Each tensor is written by at most one operation (`AXR-207`).
- An operation may not read and write the same tensor (`AXR-208`).
- The graph must be acyclic (`AXR-210`). Operations may be listed in any
  order; AIXRay computes the execution order, preferring declaration order
  among operations that are ready at the same time, so the order is
  deterministic.
- Tensors that no operation reads or writes produce warning `AXR-211`.

Tensors that are read but never written are the workload's **inputs**.

### Operation contracts

After the manifest is structurally valid, every operation is checked against
its contract (`AXR-3xx`). Contracts do not depend on the backend.

| Type | Data types | Shapes |
|---|---|---|
| `add`, `multiply` | All operands identical; numeric (not `bool`) | NumPy broadcasting: right-align the shapes; each dimension pair must be equal or contain a 1. The output has the broadcast shape. |
| `matmul` | Identical; numeric | `[M, K] x [K, N] -> [M, N]`. Both inputs 2-D (batched matmul is not in 1.0). |
| `relu` | Identical; numeric | Output shape = input shape. |
| `softmax` | Identical; floating-point | Output shape = input shape. Normalizes along `axis`. |
| `layernorm` | Identical; floating-point | Output shape = input shape. Normalizes along the single dimension `axis`. `gamma` and `beta`, if given, have shape `[x.shape[axis]]`. |

There is no implicit type promotion: mixing `f32` and `f64` in one operation
is an error (`AXR-301`). An operation's output must not have overlapping
strides (`AXR-308`).

### Semantics

The CPU reference backend defines the expected result of each operation:

- `add`, `multiply`: elementwise, computed in the operand dtype.
- `matmul`: products accumulated in double precision, rounded once to the
  output dtype.
- `relu`: `max(x, 0)`; NaN stays NaN.
- `softmax`: `exp(x - max) / sum(exp(x - max))` along `axis`, in double
  precision. A slice containing NaN, or an infinity that makes `inf - inf`,
  becomes all NaN.
- `layernorm`: `(x - mean) / sqrt(var + epsilon)` along `axis`, with
  population variance (divide by N), in double precision; then
  `* gamma + beta` if given.

Other backends are compared against these results with the workload's
tolerances (Milestone 3).

## `checks`

| Field | Type | Default | Rules |
|---|---|---|---|
| `atol` | number | `1e-5` | Absolute tolerance, ≥ 0. |
| `rtol` | number | `1e-4` | Relative tolerance, ≥ 0. |

These are not used by `aixray run`. Differential testing (Milestone 3) will treat a candidate value `c` as matching
reference value `r` when `|c − r| ≤ atol + rtol · |r|`. The exact comparison
rules, including NaN and infinity handling, will be specified with that
milestone.

## `requirements`

| Field | Type | Rules |
|---|---|---|
| `backends` | array of strings | Backend names the workload may run on, e.g. `["cpu"]`. Identifiers, no duplicates. Empty or absent means any backend. Running on a backend not in the list is an error (`AXR-405`). |

## Versioning

`schema_version` changes only when an existing manifest would be read
differently. New optional fields can be added within 1.x; fields are never
removed or reinterpreted without a new major version.
