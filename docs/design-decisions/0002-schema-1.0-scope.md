# 0002: Restrictions in manifest schema 1.0

- **Status:** accepted
- **Date:** 2026-11-16

## Context

The schema is the contract every later module (contracts, backends, fuzzing,
reports) builds on. Every feature accepted now must be supported forever
within 1.x. Starting strict and relaxing later is backward compatible;
the reverse is not.

## Decision

Schema 1.0 deliberately excludes:

| Excluded | Diagnostic | Why |
|---|---|---|
| Scalars (rank 0) and rank > 8 | `AXR-103` | Rank 0 complicates every shape rule; 8 covers the target operations with room to spare. |
| Zero-sized dimensions | `AXR-104` | Valid in frameworks and a good fuzzing edge case, but every kernel needs explicit empty-tensor semantics first. Candidate for 1.1. |
| Zero (broadcast) and negative strides | `AXR-108` | Broadcast strides create intentional aliasing; negative strides need an explicit base offset. Both need storage-offset support. |
| In-place operations | `AXR-208` | Keeps graphs single-assignment, so differential testing can compare every intermediate. |
| Multiple producers per tensor | `AXR-207` | Same reason. |
| Implicit broadcasting | (Milestone 2) | To be decided with operation contracts. |

Other choices:

- `seed` is required. A workload without a seed cannot be reproduced.
- Strides are counted in elements, not bytes, so they are independent of
  dtype. Byte alignment requirements will be expressed by backend contracts.
- Unknown fields are warnings, not errors, so manifests written for a newer
  1.x minor version still load in older tools. Typos are caught by the
  "did you mean" hint and by `--strict` in CI.
- Operation names are lowercase and matched exactly.

## Consequences

Some realistic layouts (broadcast views, negative-stride flips) cannot be
expressed yet. Each one can be added as an opt-in 1.x feature with its own
validation rules.
