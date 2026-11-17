# 0001: In-house JSON reader for manifests

- **Status:** accepted
- **Date:** 2026-11-16

## Context

Manifests are JSON. The obvious choice is a library such as nlohmann/json,
simdjson or RapidJSON. AIXRay's requirements are unusual in three ways:

1. Every diagnostic must point at a line and column. Most popular C++ JSON
   libraries do not keep source positions for parsed values.
2. Seeds are unsigned 64-bit integers and must round-trip exactly. Several
   libraries store numbers as doubles or require configuration to avoid that.
3. Duplicate object keys must be reported, not silently resolved.

## Decision

Implement a small strict RFC 8259 reader (`src/core/json.cpp`, ~400 lines)
that keeps positions, the exact number lexeme, and duplicate keys. It
enforces a nesting limit, rejects lone UTF-16 surrogates and numbers that
overflow a double, and is covered by unit tests and a mutation fuzz pass
under AddressSanitizer.

## Consequences

- The core library has no third-party runtime dependency.
- We own the parser's correctness. A libFuzzer target for it belongs in the
  sanitizer work of Milestone 8.
- Writing JSON (reports, results) uses small helpers (`json::quote`,
  `json::format_number`). If report generation grows complex, revisit this
  decision for the writer side only.
