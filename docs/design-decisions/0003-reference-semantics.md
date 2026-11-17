# 0003: Reference numerics, broadcasting and input generation

- **Status:** accepted
- **Date:** 2026-11-16

## Context

Milestone 2 makes AIXRay execute workloads. The CPU backend's results become
the reference that every other backend is compared against, so its behaviour
must be precisely defined and stable.

## Decisions

**Broadcasting.** `add` and `multiply` follow NumPy broadcasting. It is the
convention users already know from NumPy and PyTorch, and it makes the most
common pattern, a bias add (`[N, D] + [D]`), expressible without extra
tensors. The output shape must equal the broadcast shape exactly.

**No type promotion.** All operands of an operation share one dtype. Implicit
promotion rules differ between frameworks and would make the reference
ambiguous.

**Accuracy over speed.** Reductions (matmul, softmax, layernorm) accumulate
in double precision and round once to the output dtype. The reference is then
close to the exactly rounded result, and candidate backends that accumulate
in lower precision show their true error against it. Elementwise `add` and
`multiply` compute in the operand dtype, which is already correctly rounded.

**Non-finite values propagate.** NaN inputs produce NaN outputs. Softmax over
a slice containing NaN, or where `inf - inf` occurs, yields NaN for the whole
slice, matching common frameworks. Non-finite outputs are reported as warning
`AXR-408`, not as an error, because they can be the intended subject of a
test.

**Own random generator.** C++ standard distributions are
implementation-defined, so the same seed could produce different inputs with
libstdc++ and libc++. AIXRay uses xoshiro256** seeded through SplitMix64 and
its own conversion to doubles. One stream per tensor, derived from the seed
and the tensor id, keeps values stable when other tensors change. Values are
generated in logical order, independent of layout. A Python port pins the
algorithm and golden values pin the output.

**Checksums.** Each run reports an FNV-1a 64-bit hash of every tensor's raw
element bytes in logical order. Equal checksums mean bit-identical values;
this is how reproducibility is verified cheaply.

## Consequences

- The reference is slow for large matmuls. That is acceptable; performance
  measurement of real kernels is a separate concern (Milestone 5).
- Normal-distributed inputs depend on the C library's transcendental
  functions and may differ in the last bit across platforms; uniform and
  constant inputs do not.
- Changing the generator or any kernel's numerics changes checksums and
  requires a release note.
