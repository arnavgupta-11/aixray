"""Python tooling for AIXRay.

- aixray.rng: pure-Python port of AIXRay's deterministic input generator.
- aixray.reference: independent NumPy reference for the schema 1.0
  operations (needs numpy), used to cross-check the C++ CPU backend.
- aixray.ui: the local web app (`python -m aixray.ui`), standard library only.
"""

from .rng import Xoshiro256, tensor_stream_seed, uniform_values

__all__ = ["Xoshiro256", "tensor_stream_seed", "uniform_values"]

try:  # numpy is optional: only the cross-check needs it
    from .reference import RUN_FORMAT, load_run, reference_operation, run_values

    __all__ += ["RUN_FORMAT", "load_run", "reference_operation", "run_values"]
except ImportError:  # pragma: no cover
    pass
