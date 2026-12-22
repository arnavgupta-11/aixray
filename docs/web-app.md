# The AIXRay web app

A local browser front end for every AIXRay command. It runs on your machine,
drives the `aixray` binary, and needs nothing beyond Python's standard library.

![Compare tab: a fault injected into fc2 is localized and highlighted](images/web-app-compare.png)

## Start it

Build AIXRay first (`cmake --preset release && cmake --build --preset release`), then:

```bash
cd python
python3 -m aixray.ui                  # opens http://127.0.0.1:8765
python3 -m aixray.ui --port 9000 --no-browser
python3 -m aixray.ui --aixray /path/to/aixray
```

Or install the command: `pip install ./python`, then `aixray-ui`.

The server finds the binary from `--aixray`, the `AIXRAY_EXE` variable, your
`PATH`, or `build/{release,dev,asan}/aixray` in the repository.

## Layout

**Left: the workload.** A JSON editor with line numbers and an example picker
(the three examples plus the regression fixtures). *Format* pretty-prints,
*Open…* loads a file, *Save* downloads it. Below it, the **computation graph**
redraws as you type: graph inputs on the left (dashed), one row per dependency
level, each operation box showing its type, id and output shape.

**Right: actions and results**, one tab per command. Ctrl/Cmd+Enter runs the
current tab.

| Tab | What you do | What you see |
|---|---|---|
| Validate | Optionally pick a backend to check capabilities | VALID/INVALID, workload facts, diagnostics. Click a diagnostic (or press Enter on it) to select its line; error lines are marked in the gutter; failing operations are outlined in the graph |
| Run | Pick a backend (mock shows fault fields) | Per-tensor role, shape, min/max/mean, NaN/Inf, a value histogram and checksum; heatmaps of 2-D outputs |
| Compare | Reference, candidate, optional atol/rtol override, repeat count, fault | PASS/FAIL, per-tensor errors with a bar against `rtol`, the divergent operation highlighted in red in the graph, **Facts** and **Possible causes (not verified)** side by side, the reproduce command |
| Fuzz | Backends, cases, seed, max dimension, shape/value toggles, fault | Pass/fail/invalid/error bar, the **minimized reproducer** with its reduction steps and *Open in editor*, every failing case with its mutation |
| Benchmark | Backend, warm-up, iterations, fault (try `delay`) | Timing table, a per-iteration chart with the median, memory and environment. **+ Baseline** / **+ Current** collect runs; **Check for regression** gives the verdict |

Every result has **JSON** and **Report (.md)** download buttons.

**Your work is protected.** Loading an example, opening a file or opening a
fuzz reproducer asks first if you have edited the manifest since it was
loaded; so does closing the page. **Save** downloads the file but does not
turn this off, because the page cannot tell whether the download completed. **Clear** asks before discarding benchmark runs.

**Keyboard.** Tab reaches every control and shows a focus outline. In the
tab bar, the arrow keys, Home and End switch tabs. On narrow screens the
editor and graph stack above the tabs, and the tab bar scrolls sideways.

![Fuzz tab: the remainder bug minimized to a 1×1 matmul](images/web-app-fuzz.png)

## Things to try

1. Load `mlp_block`, open **Compare**, choose candidate `mock`, fault `perturb`,
   target `fc2`. The graph highlights `fc2`; the facts show its inputs match.
2. Load `matmul_relu`, open **Fuzz**, candidate `mock`, fault `remainder-bug`.
   Then *Open in editor* and **Compare** the 1×1 reproducer.
3. Load `layernorm_large_mean` and **Compare** with the default `cpu-fast`
   candidate: a real precision bug (one-pass variance) found by fuzzing.
4. In **Benchmark**, add three runs of `cpu` to Baseline and three runs of
   `mock` with fault `delay` to Current, then **Check for regression**.

## Security

- Listens on 127.0.0.1 only.
- Every API call needs a random per-session token that is embedded in the
  page, and a `127.0.0.1`/`localhost` Host header. Other websites can neither
  read the token nor pass the Host check (DNS rebinding).
- It runs only the `aixray` binary, with arguments built from validated fields
  (identifiers, bounded integers, numbers). It never uses a shell.
- Manifests and results are written to a private temporary directory that is
  deleted when the server stops.
- A Content-Security-Policy allows scripts from the app itself only.
- Plugins cannot be loaded from the web app.

## API

All endpoints take and return JSON and need the `X-AIXRay-Token` header.

| Endpoint | Body | Runs |
|---|---|---|
| `GET /api/info` | | version, `backends --format=json`, examples |
| `POST /api/validate` | `manifest`, `backend?` | `aixray validate` |
| `POST /api/run` | `manifest`, `backend`, faults | `aixray run --values` |
| `POST /api/compare` | `manifest`, `reference`, `candidate`, `atol?`, `rtol?`, `repeat?`, faults | `aixray compare` |
| `POST /api/fuzz` | `manifest`, backends, `cases`, `seed`, `max_dim`, `shapes`, `values`, faults | `aixray fuzz` |
| `POST /api/benchmark` | `manifest`, `backend`, `warmup`, `iterations`, faults | `aixray benchmark` |
| `POST /api/regression` | `baseline: [doc]`, `current: [doc]`, `threshold?` | `aixray regression` |
| `POST /api/report` | `document` | `aixray report` |

Faults: `inject`, `target`, `magnitude`, `delay_us`. Each response is
`{"exit_code", "result", "command"}`, where `result` is the command's JSON
document.
