"""Python tooling for AIXRay.

Currently provides an independent NumPy reference for the schema 1.0
operations and a pure-Python port of AIXRay's input generator, used to
cross-check the C++ CPU backend.
"""

from .reference import RUN_FORMAT, load_run, run_values, reference_operation
from .rng import Xoshiro256, tensor_stream_seed, uniform_values

__all__ = [
    "RUN_FORMAT",
    "load_run",
    "run_values",
    "reference_operation",
    "Xoshiro256",
    "tensor_stream_seed",
    "uniform_values",
]
