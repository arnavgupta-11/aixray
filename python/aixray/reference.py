"""Independent NumPy reference for the schema 1.0 operations.

Every function computes in float64 and returns float64; callers round to
the tensor dtype when comparing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

RUN_FORMAT = "aixray.run.v1"

Array = npt.NDArray[np.float64]

_SPECIAL = {"NaN": np.nan, "Infinity": np.inf, "-Infinity": -np.inf}


def load_run(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("format") != RUN_FORMAT:
        found = doc.get("format") if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(f"{path}: expected format {RUN_FORMAT!r}, got {found!r}")
    return doc


def run_values(doc: dict[str, Any]) -> dict[str, Array]:
    """Tensor id -> values (float64, logical shape) from a run document."""
    out = {}
    for t in doc["tensors"]:
        flat = [_SPECIAL[v] if isinstance(v, str) else v for v in t["values"]]
        out[t["id"]] = np.array(flat, dtype=np.float64).reshape(t["shape"])
    return out


def _softmax(x: Array, axis: int) -> Array:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return np.asarray(e / np.sum(e, axis=axis, keepdims=True), dtype=np.float64)


def _layernorm(x: Array, axis: int, eps: float, gamma: Array | None = None, beta: Array | None = None) -> Array:
    mean = np.mean(x, axis=axis, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=axis, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    if gamma is not None and beta is not None:
        shape = [1] * x.ndim
        shape[axis] = -1
        y = y * gamma.reshape(shape) + beta.reshape(shape)
    return np.asarray(y, dtype=np.float64)


def reference_operation(op: dict[str, Any], inputs: list[Array]) -> Array:
    """Evaluates one manifest operation on float64 inputs."""
    kind = op["type"]
    attrs = op.get("attributes", {})
    if kind == "add":
        return np.asarray(inputs[0] + inputs[1], dtype=np.float64)
    if kind == "multiply":
        return np.asarray(inputs[0] * inputs[1], dtype=np.float64)
    if kind == "matmul":
        return np.asarray(inputs[0] @ inputs[1], dtype=np.float64)
    if kind == "relu":
        x = inputs[0]
        return np.asarray(np.where(np.isnan(x) | (x > 0), x, 0.0), dtype=np.float64)
    if kind == "softmax":
        return _softmax(inputs[0], attrs.get("axis", -1))
    if kind == "layernorm":
        axis = attrs.get("axis", -1)
        eps = attrs.get("epsilon", 1e-5)
        if len(inputs) == 3:
            return _layernorm(inputs[0], axis, eps, inputs[1], inputs[2])
        return _layernorm(inputs[0], axis, eps)
    raise ValueError(f"unknown operation type {kind!r}")
