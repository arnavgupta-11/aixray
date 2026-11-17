# Workload manifest schema 1.0

A workload manifest is a strict JSON document (RFC 8259: no comments, no
trailing commas) that describes a small computation graph: the tensors it
uses, the operations that connect them, and how results should be checked.

`aixray validate <manifest.json>` checks a manifest against this document.
Every rule below maps to a diagnostic code in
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
given dtype is a backend capability, checked by the contract validator
(Milestone 2). The CPU reference backend will start with `f32` and `f64`.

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

Tensors that are read but never written are the workload's **inputs**. Their
values are generated from `seed` at run time.

### Not checked yet

Schema 1.0 validation is structural. It does not yet check that operation
inputs are compatible, for example that `matmul` operands are 2-D with a
matching inner dimension or that `add` operands have the same shape and
dtype. Those **operation contracts** arrive with the contract validator in
Milestone 2, under the `AXR-3xx` codes. Broadcasting semantics for `add` and
`multiply` will be decided there and documented in this file.

## `checks`

| Field | Type | Default | Rules |
|---|---|---|---|
| `atol` | number | `1e-5` | Absolute tolerance, ≥ 0. |
| `rtol` | number | `1e-4` | Relative tolerance, ≥ 0. |

Differential testing (Milestone 3) will treat a candidate value `c` as matching
reference value `r` when `|c − r| ≤ atol + rtol · |r|`. The exact comparison
rules, including NaN and infinity handling, will be specified with that
milestone.

## `requirements`

| Field | Type | Rules |
|---|---|---|
| `backends` | array of strings | Backend names the workload is intended for, e.g. `["cpu"]`. Identifiers, no duplicates. Empty or absent means any backend. Names are not checked against a backend registry yet. |

## Versioning

`schema_version` changes only when an existing manifest would be read
differently. New optional fields can be added within 1.x; fields are never
removed or reinterpreted without a new major version.
