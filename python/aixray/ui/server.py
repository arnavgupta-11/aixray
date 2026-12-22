"""AIXRay web app: a local browser front end for the aixray command-line tool.

Run:  python -m aixray.ui            (from the repository's python/ directory)
      aixray-ui                      (after `pip install ./python`)

The server only listens on 127.0.0.1. Every API call must carry the session
token embedded in the page and a localhost Host header, so other web pages
cannot drive it. It executes the `aixray` binary only, never arbitrary
commands, on manifests written to a private temporary directory.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

STATIC = Path(__file__).resolve().parent / "static"
REPO = Path(__file__).resolve().parents[3]

MAX_BODY = 8 * 1024 * 1024
TIMEOUT_S = 300
LIMITS = {"cases": 5000, "iterations": 10000, "warmup": 1000, "repeat": 20, "max_dim": 512}
FAULTS = {"none", "perturb", "nan", "remainder-bug", "fail", "delay", "nondeterministic"}
NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


class UserError(Exception):
    """A request the user can fix; reported as HTTP 400."""


def find_aixray(explicit: str | None) -> str:
    candidates = [explicit, os.environ.get("AIXRAY_EXE"), shutil.which("aixray")]
    for build in ("release", "dev", "asan"):
        candidates.append(str(REPO / "build" / build / "aixray"))
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(Path(c).resolve())
    raise SystemExit(
        "aixray-ui: cannot find the aixray binary. Build it (cmake --preset release && "
        "cmake --build --preset release) or pass --aixray=PATH / set AIXRAY_EXE."
    )


def identifier(value: Any, field: str) -> str:
    text = str(value)
    if not text or len(text) > 128 or not set(text) <= NAME_CHARS:
        raise UserError(f"{field} must be an identifier (letters, digits, _ . -)")
    return text


def bounded_int(value: Any, field: str, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise UserError(f"{field} must be an integer") from None
    if not low <= number <= high:
        raise UserError(f"{field} must be between {low} and {high}")
    return number


def non_negative(value: Any, field: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise UserError(f"{field} must be a number") from None
    if not number >= 0 or number != number or number == float("inf"):
        raise UserError(f"{field} must be a non-negative number")
    return repr(number)


class Engine:
    """Turns API requests into aixray invocations."""

    def __init__(self, exe: str) -> None:
        self.exe = exe
        self.workdir = Path(tempfile.mkdtemp(prefix="aixray-ui-"))
        self._lock = threading.Lock()
        self._counter = 0

    def _scratch(self) -> Path:
        with self._lock:
            self._counter += 1
            path = self.workdir / f"r{self._counter}"
        path.mkdir()
        return path

    def _invoke(self, args: list[str]) -> dict[str, Any]:
        proc = subprocess.run([self.exe, *args], capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        result: Any = None
        if proc.stdout.strip():
            try:
                result = json.loads(proc.stdout)
            except json.JSONDecodeError:
                result = None
        if proc.returncode == 2 or (result is None and proc.returncode != 0):
            raise UserError((proc.stderr or proc.stdout).strip() or f"aixray exited with {proc.returncode}")
        return {"exit_code": proc.returncode, "result": result, "command": "aixray " + " ".join(args)}

    def _manifest(self, body: dict[str, Any], scratch: Path) -> str:
        text = body.get("manifest")
        if not isinstance(text, str) or not text.strip():
            raise UserError("manifest is empty")
        path = scratch / "manifest.json"
        path.write_text(text, encoding="utf-8")
        return str(path)

    @staticmethod
    def _faults(body: dict[str, Any]) -> list[str]:
        args = []
        inject = body.get("inject") or ""
        if inject:
            if inject not in FAULTS:
                raise UserError(f"unknown fault {inject!r}")
            args.append(f"--inject={inject}")
            if body.get("target"):
                args.append(f"--target={identifier(body['target'], 'target')}")
            if body.get("magnitude") not in (None, ""):
                args.append(f"--magnitude={non_negative(body['magnitude'], 'magnitude')}")
            if body.get("delay_us") not in (None, ""):
                args.append(f"--delay-us={non_negative(body['delay_us'], 'delay_us')}")
        return args

    # --- API ------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        version = subprocess.run([self.exe, "version"], capture_output=True, text=True, check=False).stdout.strip()
        backends = self._invoke(["backends", "--format=json"])["result"]
        examples = []
        for folder, kind in (("examples/valid", "example"), ("tests/regression", "regression fixture")):
            for path in sorted((REPO / folder).glob("*.json")):
                examples.append({"name": path.stem, "kind": kind, "manifest": path.read_text(encoding="utf-8")})
        return {"version": version, "binary": self.exe, "backends": backends, "examples": examples}

    def validate(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        args = ["validate", self._manifest(body, scratch), "--format=json"]
        if body.get("backend"):
            args.append(f"--backend={identifier(body['backend'], 'backend')}")
            args += self._faults(body)
        return self._invoke(args)

    def run(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        backend = identifier(body.get("backend") or "cpu", "backend")
        args = ["run", self._manifest(body, scratch), f"--backend={backend}", "--format=json", "--values"]
        return self._invoke(args + self._faults(body))

    def compare(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        args = [
            "compare",
            self._manifest(body, scratch),
            f"--reference={identifier(body.get('reference') or 'cpu', 'reference')}",
            f"--candidate={identifier(body.get('candidate') or 'cpu-fast', 'candidate')}",
            "--format=json",
        ]
        for key in ("atol", "rtol"):
            if body.get(key) not in (None, ""):
                args.append(f"--{key}={non_negative(body[key], key)}")
        if body.get("repeat"):
            args.append(f"--repeat={bounded_int(body['repeat'], 'repeat', 1, LIMITS['repeat'])}")
        return self._invoke(args + self._faults(body))

    def fuzz(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        args = [
            "fuzz",
            self._manifest(body, scratch),
            f"--reference={identifier(body.get('reference') or 'cpu', 'reference')}",
            f"--candidate={identifier(body.get('candidate') or 'cpu-fast', 'candidate')}",
            f"--cases={bounded_int(body.get('cases', 100), 'cases', 1, LIMITS['cases'])}",
            f"--seed={bounded_int(body.get('seed', 0), 'seed', 0, 2**63 - 1)}",
            f"--max-dim={bounded_int(body.get('max_dim', 32), 'max_dim', 1, LIMITS['max_dim'])}",
            "--format=json",
        ]
        if body.get("shapes") is False:
            args.append("--no-shapes")
        if body.get("values") is False:
            args.append("--no-values")
        return self._invoke(args + self._faults(body))

    def benchmark(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        args = [
            "benchmark",
            self._manifest(body, scratch),
            f"--backend={identifier(body.get('backend') or 'cpu', 'backend')}",
            f"--warmup={bounded_int(body.get('warmup', 10), 'warmup', 0, LIMITS['warmup'])}",
            f"--iterations={bounded_int(body.get('iterations', 100), 'iterations', 1, LIMITS['iterations'])}",
            "--format=json",
        ]
        return self._invoke(args + self._faults(body))

    def regression(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        args = ["regression", "--format=json"]
        for side in ("baseline", "current"):
            docs = body.get(side)
            if not isinstance(docs, list) or not docs or len(docs) > 50:
                raise UserError(f"{side} must be a list of 1 to 50 benchmark results")
            for i, doc in enumerate(docs):
                path = scratch / f"{side}{i}.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                args.append(f"--{side}={path}")
        if body.get("threshold") not in (None, ""):
            args.append(f"--threshold={non_negative(body['threshold'], 'threshold')}")
        return self._invoke(args)

    def report(self, body: dict[str, Any]) -> dict[str, Any]:
        scratch = self._scratch()
        doc = body.get("document")
        if not isinstance(doc, dict):
            raise UserError("document must be an AIXRay result object")
        path = scratch / "result.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        proc = subprocess.run(
            [self.exe, "report", str(path)], capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
        if proc.returncode != 0:
            raise UserError(proc.stderr.strip() or "report failed")
        return {"exit_code": 0, "markdown": proc.stdout}


def make_handler(engine: Engine, token: str, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    routes = {
        "/api/validate": engine.validate,
        "/api/run": engine.run,
        "/api/compare": engine.compare,
        "/api/fuzz": engine.fuzz,
        "/api/benchmark": engine.benchmark,
        "/api/regression": engine.regression,
        "/api/report": engine.report,
    }
    content_types = {
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "aixray-ui"

        def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
            if os.environ.get("AIXRAY_UI_LOG"):
                super().log_message(fmt, *args)

        def _send(self, status: int, payload: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
            )
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
            path = self.path.split("?", 1)[0]
            if path == "/api/info":
                if self.headers.get("X-AIXRay-Token") != token:
                    return self._json(HTTPStatus.FORBIDDEN, {"error": "missing or wrong session token"})
                try:
                    return self._json(HTTPStatus.OK, engine.info())
                except UserError as e:
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            file = (STATIC / name).resolve()
            if STATIC not in file.parents or not file.is_file():
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            data = file.read_bytes()
            if name == "index.html":
                data = data.replace(b"__AIXRAY_TOKEN__", token.encode())
            return self._send(HTTPStatus.OK, data, content_types.get(file.suffix, "application/octet-stream"))

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok() or self.headers.get("X-AIXRay-Token") != token:
                return self._json(HTTPStatus.FORBIDDEN, {"error": "missing or wrong session token"})
            route = routes.get(self.path)
            if route is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise UserError("request body must be a JSON object")
                return self._json(HTTPStatus.OK, route(body))
            except (UserError, json.JSONDecodeError) as e:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except subprocess.TimeoutExpired:
                return self._json(HTTPStatus.GATEWAY_TIMEOUT, {"error": f"aixray took longer than {TIMEOUT_S} s"})

    return Handler


def serve(port: int, exe: str, open_browser: bool) -> None:
    engine = Engine(exe)
    token = secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine, token, port))
    actual = httpd.server_address[1]
    if actual != port:  # port 0: rebuild the handler with the real port
        httpd.RequestHandlerClass = make_handler(engine, token, actual)
    url = f"http://127.0.0.1:{actual}/"
    print(f"AIXRay web app: {url}  (using {exe}; Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        shutil.rmtree(engine.workdir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aixray-ui", description="Local web app for AIXRay.")
    parser.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; 0 = any free port)")
    parser.add_argument("--aixray", help="path to the aixray binary (default: $AIXRAY_EXE, PATH, or build/*/aixray)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args(argv)
    serve(args.port, find_aixray(args.aixray), not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
