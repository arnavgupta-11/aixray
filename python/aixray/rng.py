"""Pure-Python port of AIXRay's deterministic input generator.

Mirrors src/core/random.cpp: xoshiro256** seeded through SplitMix64, with a
per-tensor stream derived from the workload seed and the tensor id.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1


def splitmix64(state: int) -> tuple[int, int]:
    """Returns (new_state, output)."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, z ^ (z >> 31)


def fnv1a64(data: bytes, h: int = 0xCBF29CE484222325) -> int:
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & MASK64
    return h


def tensor_stream_seed(workload_seed: int, tensor_id: str) -> int:
    _, out = splitmix64(workload_seed ^ fnv1a64(tensor_id.encode("utf-8")))
    return out


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


class Xoshiro256:
    def __init__(self, seed: int) -> None:
        state = seed
        self.s = []
        for _ in range(4):
            state, word = splitmix64(state)
            self.s.append(word)

    def next(self) -> int:
        s = self.s
        result = (_rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def uniform01(self) -> float:
        return (self.next() >> 11) * 2.0**-53


def uniform_values(workload_seed: int, tensor_id: str, count: int, low: float = -1.0, high: float = 1.0) -> list[float]:
    """Values of a uniform-initialized input, in row-major order, as doubles
    (before rounding to the tensor's dtype)."""
    rng = Xoshiro256(tensor_stream_seed(workload_seed, tensor_id))
    return [low + (high - low) * rng.uniform01() for _ in range(count)]
