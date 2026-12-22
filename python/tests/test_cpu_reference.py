"""Cross-checks the C++ CPU backend against an independent NumPy reference.

Each operation is checked in isolation: its inputs are taken from the values
AIXRay recorded, recomputed in float64 with NumPy, rounded to the tensor's
dtype, and compared with the recorded output. Because the CPU backend also
accumulates in double and rounds once, the two must agree to within one or
two units in the last place.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aixray import load_run, reference_operation, run_values, uniform_values


def run(exe: str, manifest: Path, out: Path) -> dict[str, Any]:
    proc = subprocess.run([exe, "run", str(manifest), f"--output={out}"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return load_run(out)


def check_against_numpy(manifest: dict[str, Any], doc: dict[str, Any]) -> None:
    values = run_values(doc)
    dtypes = {t["id"]: t["dtype"] for t in manifest["tensors"]}
    for op in manifest["operations"]:
        inputs = [values[i] for i in op["inputs"]]
        out_id = op["outputs"][0]
        np_dtype = np.float32 if dtypes[out_id] == "f32" else np.float64
        expected = reference_operation(op, inputs).astype(np_dtype).astype(np.float64)
        actual = values[out_id]
        assert actual.shape == expected.shape, op["id"]
        # f32: a few ulp at 1.0 is ~2.4e-7; scale with magnitude.
        tol = float(4 * np.finfo(np_dtype).eps)
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, err_msg=f"operation {op['id']}")


def example_manifests(repo: Path) -> list[Path]:
    return sorted((repo / "examples" / "valid").glob("*.json"))


@pytest.mark.parametrize("name", ["matmul_relu", "mlp_block", "residual_layernorm"])
def test_examples_match_numpy(aixray_exe, repo, tmp_path, name):
    manifest_path = repo / "examples" / "valid" / f"{name}.json"
    doc = run(aixray_exe, manifest_path, tmp_path / "run.json")
    check_against_numpy(json.loads(manifest_path.read_text()), doc)


def tensor(tid, shape, dtype="f32", **extra):
    return {"id": tid, "shape": shape, "dtype": dtype, **extra}


GENERATED = {
    # NumPy broadcasting across ranks.
    "broadcast": {
        "tensors": [
            tensor("a", [4, 1, 3]),
            tensor("b", [5, 1]),
            tensor("c", [4, 5, 3]),
            tensor("d", [3]),
            tensor("e", [4, 5, 3]),
        ],
        "operations": [
            {"id": "add", "type": "add", "inputs": ["a", "b"], "outputs": ["c"]},
            {"id": "mul", "type": "multiply", "inputs": ["c", "d"], "outputs": ["e"]},
        ],
    },
    # Transposed (column-major) and padded strided operands, strided output.
    "strided_matmul": {
        "tensors": [
            tensor("a", [5, 7], layout="strided", strides=[1, 5]),
            tensor("b", [7, 3], layout="strided", strides=[4, 1]),
            tensor("c", [5, 3], layout="strided", strides=[1, 6]),
        ],
        "operations": [{"id": "mm", "type": "matmul", "inputs": ["a", "b"], "outputs": ["c"]}],
    },
    # Reductions along a non-last axis, normal-distributed inputs, f64.
    "axis0_f64": {
        "tensors": [
            tensor("x", [6, 4, 3], "f64", init={"distribution": "normal", "mean": 2, "std": 3}),
            tensor("s", [6, 4, 3], "f64"),
            tensor("y", [6, 4, 3], "f64"),
        ],
        "operations": [
            {"id": "sm", "type": "softmax", "inputs": ["x"], "outputs": ["s"], "attributes": {"axis": 0}},
            {
                "id": "ln",
                "type": "layernorm",
                "inputs": ["s"],
                "outputs": ["y"],
                "attributes": {"axis": 1, "epsilon": 0.001},
            },
        ],
    },
    "relu_negative_range": {
        "tensors": [tensor("x", [33], init={"distribution": "uniform", "low": -5, "high": 1}), tensor("y", [33])],
        "operations": [{"id": "r", "type": "relu", "inputs": ["x"], "outputs": ["y"]}],
    },
}


@pytest.mark.parametrize("name", sorted(GENERATED))
def test_generated_workloads_match_numpy(aixray_exe, tmp_path, name):
    manifest = {"schema_version": "1.0", "name": name, "seed": 1234, **GENERATED[name]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    doc = run(aixray_exe, path, tmp_path / "run.json")
    check_against_numpy(manifest, doc)


def test_inputs_match_python_generator_bit_for_bit(aixray_exe, repo, tmp_path):
    manifest_path = repo / "examples" / "valid" / "matmul_relu.json"
    manifest = json.loads(manifest_path.read_text())
    doc = run(aixray_exe, manifest_path, tmp_path / "run.json")
    values = run_values(doc)
    for tid in ("A", "B"):
        expected = np.array(uniform_values(manifest["seed"], tid, values[tid].size), dtype=np.float32)
        assert np.array_equal(values[tid].ravel().astype(np.float32), expected), tid


def test_same_seed_same_checksums_and_layout_independent_inputs(aixray_exe, tmp_path):
    base = {
        "schema_version": "1.0",
        "name": "layout",
        "seed": 99,
        "tensors": [tensor("x", [4, 6]), tensor("y", [4, 6])],
        "operations": [{"id": "r", "type": "relu", "inputs": ["x"], "outputs": ["y"]}],
    }
    strided = json.loads(json.dumps(base))
    strided["tensors"][0].update(layout="strided", strides=[1, 4])

    docs = []
    for i, m in enumerate([base, base, strided]):
        p = tmp_path / f"m{i}.json"
        p.write_text(json.dumps(m))
        docs.append(run(aixray_exe, p, tmp_path / f"r{i}.json"))

    checksums = [{t["id"]: t["stats"]["checksum"] for t in d["tensors"]} for d in docs]
    assert checksums[0] == checksums[1]  # reproducible
    # Same logical values regardless of the input's memory layout.
    assert checksums[0] == checksums[2]
    assert run_values(docs[0])["y"].tolist() == run_values(docs[2])["y"].tolist()
