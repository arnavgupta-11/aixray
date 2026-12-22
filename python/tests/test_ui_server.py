"""Tests for the web app's HTTP API (python -m aixray.ui)."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from aixray.ui import server


@pytest.fixture(scope="module")
def app(aixray_exe):
    engine = server.Engine(aixray_exe)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(engine, "unused", 0))
    port = httpd.server_address[1]
    token = "test-token"
    httpd.RequestHandlerClass = server.make_handler(engine, token, port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", token
    httpd.shutdown()


def call(app, path, body=None, token=None, host=None):
    base, real_token = app
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET")
    req.add_header("X-AIXRay-Token", real_token if token is None else token)
    if host:
        req.add_header("Host", host)
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data, timeout=120) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(app, path, body, **kw):
    status, raw = call(app, path, body, **kw)
    return status, json.loads(raw)


def test_page_embeds_token(app):
    status, raw = call(app, "/")
    assert status == 200
    html = raw.decode()
    assert 'content="test-token"' in html
    assert "__AIXRAY_TOKEN__" not in html
    assert call(app, "/app.js")[0] == 200
    assert call(app, "/../server.py")[0] == 404


def test_rejects_missing_token_and_foreign_host(app):
    assert post(app, "/api/validate", {"manifest": "{}"}, token="wrong")[0] == 403
    assert post(app, "/api/validate", {"manifest": "{}"}, host="evil.example:80")[0] == 403
    assert call(app, "/api/info", token="")[0] == 403


def test_info_lists_backends_and_examples(app):
    status, raw = call(app, "/api/info")
    info = json.loads(raw)
    assert status == 200
    assert [b["name"] for b in info["backends"]["backends"]] == ["cpu", "cpu-fast", "mock"]
    names = {e["name"] for e in info["examples"]}
    assert {"matmul_relu", "mlp_block", "remainder_bug_k1"} <= names


def manifest(repo, name):
    return (repo / "examples" / "valid" / f"{name}.json").read_text()


def test_validate_and_run(app, repo):
    status, res = post(app, "/api/validate", {"manifest": manifest(repo, "matmul_relu"), "backend": "cpu"})
    assert status == 200 and res["exit_code"] == 0 and res["result"]["valid"] is True
    status, res = post(app, "/api/validate", {"manifest": '{"schema_version": "1.0",}'})
    assert res["exit_code"] == 1 and res["result"]["diagnostics"][0]["code"] == "AXR-002"
    status, res = post(app, "/api/run", {"manifest": manifest(repo, "matmul_relu")})
    assert res["result"]["status"] == "ok"
    assert len(res["result"]["tensors"][0]["values"]) == 32


def test_compare_with_fault_and_fuzz(app, repo):
    status, res = post(
        app,
        "/api/compare",
        {"manifest": manifest(repo, "mlp_block"), "candidate": "mock", "inject": "perturb", "target": "act1"},
    )
    assert res["result"]["status"] == "fail"
    assert res["result"]["attribution"]["operation"] == "act1"
    status, res = post(
        app,
        "/api/fuzz",
        {
            "manifest": manifest(repo, "matmul_relu"),
            "candidate": "mock",
            "inject": "remainder-bug",
            "cases": 40,
            "seed": 42,
        },
    )
    assert res["result"]["summary"]["failed"] > 0
    assert res["result"]["minimized"]["operations"] == 1


def test_benchmark_regression_and_report(app, repo):
    body = {"manifest": manifest(repo, "matmul_relu"), "warmup": 1, "iterations": 10}
    runs = [post(app, "/api/benchmark", body)[1]["result"] for _ in range(2)]
    assert all(r["status"] == "ok" for r in runs)
    status, res = post(app, "/api/regression", {"baseline": [runs[0]], "current": [runs[1]]})
    assert status == 200 and res["result"]["format"] == "aixray.regression.v1"
    status, res = post(app, "/api/report", {"document": runs[0]})
    assert status == 200 and res["markdown"].startswith("# AIXRay benchmark")


def test_rejects_bad_input(app, repo):
    m = manifest(repo, "matmul_relu")
    assert post(app, "/api/run", {"manifest": m, "backend": "cpu; rm -rf /"})[0] == 400
    assert post(app, "/api/compare", {"manifest": m, "inject": "explode"})[0] == 400
    assert post(app, "/api/fuzz", {"manifest": m, "cases": 10**9})[0] == 400
    assert post(app, "/api/run", {"manifest": ""})[0] == 400
    assert post(app, "/api/nope", {})[0] == 404
    status, res = post(app, "/api/run", {"manifest": m, "backend": "gpu"})
    assert status == 200 and res["exit_code"] == 1
    assert re.search("AXR-401", json.dumps(res["result"]))
