// AIXRay web app. Talks to the local server (python -m aixray.ui), which runs
// the aixray binary. No external dependencies.
"use strict";

const TOKEN = document.querySelector('meta[name="aixray-token"]').content;
const FAULTS = ["none", "perturb", "nan", "remainder-bug", "fail", "delay", "nondeterministic"];
const state = { info: null, backends: [], tab: "validate", last: null, baseline: [], current: [], highlight: {} };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, ...children) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  for (const c of children.flat()) if (c) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

function fmt(v, digits = 4) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}

function download(name, text, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- API

async function api(path, body) {
  const init = { headers: { "X-AIXRay-Token": TOKEN } };
  if (body !== undefined) {
    init.method = "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(path, init);
  let data;
  try { data = await res.json(); } catch { data = { error: `HTTP ${res.status}` }; }
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function setStatus(text, busy = false) {
  const s = $("#status");
  s.textContent = text;
  s.classList.toggle("busy", busy);
}

// ---------------------------------------------------------------- Editor

const editor = $("#manifest");
const gutter = $("#gutter");

function updateGutter() {
  const lines = editor.value.split("\n").length;
  gutter.textContent = "";
  for (let i = 1; i <= lines; i++) {
    const mark = state.highlight[i];
    gutter.append(mark ? el("span", { class: mark, text: String(i) }) : String(i), "\n");
  }
  gutter.scrollTop = editor.scrollTop;
}

editor.addEventListener("input", () => { state.highlight = {}; updateGutter(); scheduleGraph(); });
editor.addEventListener("scroll", () => { gutter.scrollTop = editor.scrollTop; });
editor.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const { selectionStart: s, selectionEnd: t } = editor;
    editor.setRangeText("  ", s, t, "end");
    editor.dispatchEvent(new Event("input"));
  }
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); act(state.tab); }
});

function jumpToLine(line) {
  if (!line) return;
  const lines = editor.value.split("\n");
  let pos = 0;
  for (let i = 0; i < line - 1 && i < lines.length; i++) pos += lines[i].length + 1;
  editor.focus();
  editor.setSelectionRange(pos, pos + (lines[line - 1] || "").length);
  const lineHeight = parseFloat(getComputedStyle(editor).lineHeight) || 18;
  editor.scrollTop = Math.max(0, (line - 4) * lineHeight);
}

// The text as last loaded into the editor; edits after that count as unsaved.
state.savedText = "";
const hasUnsavedEdits = () => editor.value !== state.savedText;

function setManifest(text, { keepSavedState = false } = {}) {
  editor.value = text;
  if (!keepSavedState) state.savedText = text;
  state.highlight = {};
  updateGutter();
  drawGraph();
}

// Loads new text into the editor, asking first if that would discard edits.
// Returns false if the user chose to keep their edits.
function replaceManifest(text, what) {
  if (hasUnsavedEdits() && editor.value.trim() !== "" &&
      !window.confirm(`Replace the manifest with ${what}? Your edits will be lost unless you saved them.`)) {
    setStatus("Kept your edits.");
    return false;
  }
  setManifest(text);
  return true;
}

window.addEventListener("beforeunload", (e) => {
  if (!hasUnsavedEdits()) return;
  e.preventDefault();
  e.returnValue = "";  // older browsers need this as well
});

$("#format-btn").addEventListener("click", () => {
  try { setManifest(JSON.stringify(JSON.parse(editor.value), null, 2) + "\n", { keepSavedState: true }); setStatus("Formatted."); }
  catch (e) { setStatus("Cannot format: " + e.message); }
});
$("#upload-btn").addEventListener("click", () => $("#upload-input").click());
$("#upload-input").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f && replaceManifest(await f.text(), `the file ${f.name}`)) setStatus(`Opened ${f.name}.`);
  e.target.value = "";
});
$("#download-manifest-btn").addEventListener("click", () => {
  let name = "workload";
  try { name = JSON.parse(editor.value).name || name; } catch { /* keep default */ }
  // Edits still count as unsaved: the page cannot tell whether the browser's
  // save dialog was completed, so it keeps protecting them.
  download(`${name}.json`, editor.value);
});

// ---------------------------------------------------------------- Graph

let graphTimer = null;
function scheduleGraph() { clearTimeout(graphTimer); graphTimer = setTimeout(drawGraph, 250); }

// Highlights: { ops: {id: "bad"|"flag"|"ok"} }
function drawGraph(marks = state.graphMarks || {}) {
  state.graphMarks = marks;
  const host = $("#graph");
  const note = $("#graph-note");
  host.textContent = "";
  let m;
  try { m = JSON.parse(editor.value); } catch { note.textContent = "fix the JSON to see the graph"; return; }
  const ops = Array.isArray(m.operations) ? m.operations.filter((o) => o && typeof o.id === "string") : [];
  const tensors = new Map((Array.isArray(m.tensors) ? m.tensors : []).filter((t) => t && t.id).map((t) => [t.id, t]));
  if (!ops.length) { note.textContent = "no operations"; return; }

  const producer = new Map();
  ops.forEach((o, i) => (o.outputs || []).forEach((t) => producer.set(t, i)));
  const depth = new Array(ops.length).fill(null);
  const visiting = new Set();
  const depthOf = (i) => {
    if (depth[i] !== null) return depth[i];
    if (visiting.has(i)) return 1; // cycle: validation reports it
    visiting.add(i);
    let d = 1;
    for (const t of ops[i].inputs || []) if (producer.has(t)) d = Math.max(d, depthOf(producer.get(t)) + 1);
    visiting.delete(i);
    return (depth[i] = d);
  };
  ops.forEach((_, i) => depthOf(i));

  // Top-down layout: one row per dependency depth; graph inputs sit in a
  // left column beside the first operation that reads them.
  const W = 172, H = 48, GX = 46, GY = 26, PAD = 10;
  const rows = [];
  ops.forEach((o, i) => { (rows[depth[i] - 1] ||= []).push(i); });
  const inputRow = new Map();
  rows.forEach((row, r) => row.forEach((i) => (ops[i].inputs || []).forEach((t) => {
    if (!producer.has(t) && !inputRow.has(t)) inputRow.set(t, r);
  })));
  const inputsPerRow = rows.map((_, r) => [...inputRow.entries()].filter(([, rr]) => rr === r).map(([t]) => t));
  const hasInputs = inputRow.size > 0;
  const x0 = PAD + (hasInputs ? W + GX : 0);
  const pos = new Map();
  let y = PAD, width = 0;
  rows.forEach((row, r) => {
    const stack = inputsPerRow[r];
    const rowH = Math.max(1, stack.length) * (H + 10) - 10;
    stack.forEach((t, k) => pos.set("input:" + t, { x: PAD, y: y + k * (H + 10), n: { kind: "input", id: t } }));
    row.forEach((i, k) => {
      const x = x0 + k * (W + GX);
      pos.set("op:" + ops[i].id, { x, y: y + (rowH - H) / 2, n: { kind: "op", id: ops[i].id, index: i } });
      width = Math.max(width, x + W + PAD);
    });
    y += rowH + GY;
  });
  const height = y - GY + PAD;
  width = Math.max(width, PAD * 2 + W);
  const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Computation graph" });
  root.append(svg("defs", {}, svg("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" },
    svg("path", { d: "M0 0L10 5L0 10z", fill: "#9aa5b1" }))));

  const shape = (id) => { const t = tensors.get(id); return t && Array.isArray(t.shape) ? `[${t.shape.join(",")}]` : ""; };
  // Edges first, so boxes sit on top.
  ops.forEach((o) => {
    const to = pos.get("op:" + o.id);
    for (const t of o.inputs || []) {
      const from = producer.has(t) ? pos.get("op:" + ops[producer.get(t)].id) : pos.get("input:" + t);
      if (!from || !to || from === to) continue;
      const cls = "edge" + (marks[o.id] === "bad" ? " bad" : "");
      let d;
      if (from.n.kind === "input") {
        const x1 = from.x + W, y1 = from.y + H / 2, x2 = to.x - 2, y2 = to.y + H / 2, mx = (x1 + x2) / 2;
        d = `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`;
      } else {
        const x1 = from.x + W / 2, y1 = from.y + H, x2 = to.x + W / 2, y2 = to.y - 2, my = (y1 + y2) / 2;
        d = `M${x1} ${y1} C${x1} ${my} ${x2} ${my} ${x2} ${y2}`;
      }
      root.append(svg("path", { class: cls, d, "marker-end": "url(#arrow)" }));
    }
  });
  for (const { x, y: ny, n } of pos.values()) {
    const g = svg("g", { class: "node " + (n.kind === "input" ? "input" : marks[n.id] || ""), transform: `translate(${x},${ny})` });
    g.append(svg("rect", { width: W, height: H, rx: 8 }));
    if (n.kind === "input") {
      g.append(svg("text", { x: 10, y: 20 }, n.id), svg("text", { class: "sub", x: 10, y: 37 }, `input ${shape(n.id)}`));
    } else {
      const o = ops[n.index];
      const out = (o.outputs || [])[0] || "?";
      g.append(svg("text", { x: 10, y: 20, "font-weight": 600 }, `${o.type || "?"}  ·  ${o.id}`),
        svg("text", { class: "sub", x: 10, y: 37 }, `→ ${out} ${shape(out)}`));
      g.append(svg("title", {}, `${o.id}: ${o.type}(${(o.inputs || []).join(", ")}) -> ${out}`));
    }
    root.append(g);
  }
  host.append(root);
  const flagged = root.querySelector(".node.bad, .node.flag");
  if (flagged) {
    const box = flagged.getBBox ? flagged.getBoundingClientRect() : null;
    const hostBox = host.getBoundingClientRect();
    if (box) host.scrollTop += box.top - hostBox.top - hostBox.height / 3;
  }
  note.textContent = `${ops.length} operation${ops.length === 1 ? "" : "s"}, ${tensors.size} tensors`;
}

// ---------------------------------------------------------------- Forms

function backendOptions(select) {
  const mode = select.dataset.backends;
  select.textContent = "";
  if (mode === "optional") select.append(el("option", { value: "", text: "none (contracts only)" }));
  for (const b of state.backends) select.append(el("option", { value: b.name, text: `${b.name} (${b.kind})` }));
  if (select.dataset.default) select.value = select.dataset.default;
  else if (mode === "all") select.value = "cpu";
}

function faultFields(container) {
  container.textContent = "";
  container.append(
    el("label", { class: "fault" }, "Fault (mock)", el("select", { "data-field": "inject" }, FAULTS.map((f) => el("option", { value: f === "none" ? "" : f, text: f })))),
    el("label", { class: "fault" }, "Target op", el("input", { "data-field": "target", type: "text", placeholder: "first", size: 8 })),
    el("label", { class: "fault" }, "Magnitude", el("input", { "data-field": "magnitude", type: "text", placeholder: "1e-3", size: 6 })),
    el("label", { class: "fault" }, "Delay µs", el("input", { "data-field": "delay_us", type: "text", placeholder: "1000", size: 6 })),
  );
}

function refreshFaultVisibility(panel) {
  const uses = $$('select[data-field="backend"], select[data-field="candidate"]', panel).some((s) => s.value === "mock");
  $$(".fault", panel).forEach((f) => (f.style.display = uses ? "" : "none"));
}

function gather(panel) {
  const body = { manifest: editor.value };
  for (const f of $$("[data-field]", panel)) {
    if (f.closest(".fault") && f.closest(".fault").style.display === "none") continue;
    const v = f.type === "checkbox" ? f.checked : f.value.trim();
    if (v === "" ) continue;
    body[f.dataset.field] = f.type === "number" ? Number(v) : v;
  }
  return body;
}

function selectTab(t, { focus = false } = {}) {
  state.tab = t.dataset.tab;
  $$(".tab").forEach((x) => {
    const on = x === t;
    x.classList.toggle("active", on);
    x.setAttribute("aria-selected", String(on));
    x.tabIndex = on ? 0 : -1;
  });
  $$(".tab-panel").forEach((p) => (p.hidden = p.dataset.panel !== state.tab));
  if (focus) t.focus();
  t.scrollIntoView({ block: "nearest", inline: "nearest" });
}
// Arrow keys, Home and End move between tabs (WAI-ARIA tabs pattern).
$(".tabs").addEventListener("keydown", (e) => {
  const tabs = $$(".tab");
  const i = tabs.indexOf(document.activeElement);
  if (i < 0) return;
  const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (next === undefined) return;
  e.preventDefault();
  selectTab(tabs[(next + tabs.length) % tabs.length], { focus: true });
});
$$(".tab").forEach((t) => t.addEventListener("click", () => {
  selectTab(t);
}));
$$("[data-action]").forEach((b) => b.addEventListener("click", () => act(b.dataset.action)));

// ---------------------------------------------------------------- Actions

async function act(kind) {
  const panel = $(`.tab-panel[data-panel="${kind}"]`);
  const body = gather(panel);
  const button = $(`[data-action="${kind}"]`, panel);
  button.disabled = true;
  setStatus(`Running ${kind}…`, true);
  const t0 = performance.now();
  try {
    const res = await api(`/api/${kind}`, body);
    setStatus(`${kind} finished in ${((performance.now() - t0) / 1000).toFixed(2)} s · ${res.command}`);
    state.last = { kind, result: res.result };
    render(kind, res.result);
  } catch (e) {
    setStatus(`${kind} could not run.`);
    $("#result").replaceChildren(el("div", { class: "errorbox", text: e.message }));
  } finally {
    button.disabled = false;
  }
}

function markLines(diags) {
  state.highlight = {};
  for (const d of diags || []) {
    if (!d.line) continue;
    const cls = d.severity === "error" ? "err" : d.severity === "warning" ? "warn" : null;
    if (cls && state.highlight[d.line] !== "err") state.highlight[d.line] = cls;
  }
  updateGutter();
}

function opMarksFromDiags(diags) {
  const marks = {};
  let m;
  try { m = JSON.parse(editor.value); } catch { return marks; }
  for (const d of diags || []) {
    const match = /^\/operations\/(\d+)/.exec(d.path || "");
    if (match && m.operations && m.operations[+match[1]]) {
      const id = m.operations[+match[1]].id;
      if (d.severity === "error") marks[id] = "flag";
    }
  }
  return marks;
}

// ---------------------------------------------------------------- Rendering

function verdict(cls, badge, text, actions = []) {
  return el("div", { class: "verdict " + cls }, el("span", { class: "badge", text: badge }), el("div", { class: "text" }, text), el("div", { class: "actions" }, actions));
}

function downloads(kind, doc) {
  const name = (doc && doc.workload && (doc.workload.name || doc.workload)) || "aixray";
  return [
    el("button", { class: "btn small", onclick: () => download(`${name}-${kind}.json`, JSON.stringify(doc, null, 2)) }, "JSON"),
    el("button", { class: "btn small", onclick: async () => {
      try { const r = await api("/api/report", { document: doc }); download(`${name}-${kind}.md`, r.markdown, "text/markdown"); }
      catch (e) { setStatus("Report failed: " + e.message); }
    } }, "Report (.md)"),
  ];
}

function diagnosticsList(diags) {
  if (!diags || !diags.length) return el("p", { class: "muted", text: "No diagnostics." });
  return el("div", {}, diags.map((d) => el(d.line ? "button" : "div", d.line
      ? { type: "button", class: "diag jump " + d.severity, title: "Jump to line " + d.line, onclick: () => jumpToLine(d.line) }
      : { class: "diag " + d.severity },
    el("span", { class: "code", text: d.code }),
    el("span", { class: "msg", text: d.message }),
    d.path || d.line ? el("span", { class: "meta" }, d.path ? el("span", { class: "mono", text: d.path }) : null, d.line ? ` · line ${d.line}:${d.column}` : null) : null,
    d.expected && d.expected.length ? el("span", { class: "meta" }, el("b", { text: "expected " }), d.expected.join(", ")) : null,
    d.received && d.received.length ? el("span", { class: "meta" }, el("b", { text: "received " }), d.received.join(", ")) : null,
    d.hint ? el("span", { class: "meta" }, el("b", { text: "hint " }), d.hint) : null,
  )));
}

function render(kind, doc) {
  const out = $("#result");
  out.textContent = "";
  if (!doc) { out.append(el("div", { class: "errorbox", text: "No result was returned." })); return; }
  const renderers = { validate: renderValidate, run: renderRun, compare: renderCompare, fuzz: renderFuzz, benchmark: renderBenchmark, regression: renderRegression };
  renderers[kind](doc, out);
}

function renderValidate(doc, out) {
  markLines(doc.diagnostics);
  drawGraph(opMarksFromDiags(doc.diagnostics));
  const errors = (doc.diagnostics || []).filter((d) => d.severity === "error").length;
  const warnings = (doc.diagnostics || []).filter((d) => d.severity === "warning").length;
  if (doc.valid) {
    const w = doc.workload;
    out.append(verdict("ok", "VALID", `${w.name}: ${w.operation_count} operations, ${w.tensor_count} tensors, ${warnings} warning(s)${doc.backend ? `; backend '${doc.backend}' can run it` : ""}.`));
    out.append(el("dl", { class: "kv" },
      el("dt", { text: "Schema" }), el("dd", { text: w.schema_version }),
      el("dt", { text: "Seed" }), el("dd", { text: String(w.seed) }),
      el("dt", { text: "Fingerprint" }), el("dd", { text: w.fingerprint }),
      el("dt", { text: "Inputs" }), el("dd", { text: w.inputs.join(", ") }),
      el("dt", { text: "Outputs" }), el("dd", { text: w.outputs.join(", ") + (w.outputs_inferred ? " (inferred)" : "") }),
      el("dt", { text: "Execution order" }), el("dd", { text: w.execution_order.join(" → ") }),
      el("dt", { text: "Tolerance" }), el("dd", { text: `atol ${w.atol}, rtol ${w.rtol}` })));
  } else {
    out.append(verdict("fail", "INVALID", `${errors} error(s), ${warnings} warning(s). Click a finding to jump to its line.`));
  }
  out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
}

function histogram(values, width = 110, height = 26) {
  const finite = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  const s = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}` });
  if (!finite.length) return s;
  let lo = Infinity, hi = -Infinity;
  for (const v of finite) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const bins = 22, counts = new Array(bins).fill(0);
  for (const v of finite) counts[hi === lo ? 0 : Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))]++;
  const max = Math.max(...counts), bw = width / bins;
  counts.forEach((c, i) => {
    const h = max ? (c / max) * (height - 2) : 0;
    s.append(svg("rect", { x: i * bw + 0.5, y: height - h, width: bw - 1, height: h, fill: "#0f766e", opacity: 0.75 }));
  });
  return s;
}

function heatmap(values, shape) {
  if (!shape || shape.length !== 2 || !values) return null;
  const [r, c] = shape;
  if (r * c > 40000) return null;
  const canvas = el("canvas", { class: "heat", width: c, height: r });
  const scale = Math.max(1, Math.min(6, Math.floor(240 / Math.max(r, c))));
  canvas.style.width = c * scale + "px";
  canvas.style.height = r * scale + "px";
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(c, r);
  const finite = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  const lim = Math.max(1e-30, ...finite.map(Math.abs));
  values.forEach((v, i) => {
    const p = i * 4;
    if (typeof v !== "number" || !Number.isFinite(v)) { img.data.set([0, 0, 0, 255], p); return; }
    const t = v / lim; // diverging: negative blue, positive red
    const a = Math.abs(t);
    img.data.set(t >= 0 ? [255, Math.round(255 * (1 - a)), Math.round(255 * (1 - a)), 255] : [Math.round(255 * (1 - a)), Math.round(255 * (1 - a)), 255, 255], p);
  });
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function renderRun(doc, out) {
  markLines(doc.diagnostics);
  drawGraph({});
  if (doc.status !== "ok") {
    out.append(verdict("fail", "NOT RUN", "The workload did not execute.", downloads("run", doc)));
    out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
    return;
  }
  const warn = (doc.diagnostics || []).some((d) => d.severity === "warning");
  out.append(verdict(warn ? "warn" : "ok", warn ? "RAN" : "OK", `Ran '${doc.workload.name}' on backend '${doc.backend}' with seed ${doc.workload.seed}. Execution ${fmt(doc.timing_ms.execution)} ms (single run).`, downloads("run", doc)));
  const maps = [];
  const rows = doc.tensors.map((t) => {
    const heat = t.role === "output" ? heatmap(t.values, t.shape) : null;
    if (heat) maps.push(el("figure", { class: "map" }, heat, el("figcaption", { class: "mono small", text: `${t.id} [${t.shape.join(", ")}]` })));
    return el("tr", {},
      el("td", { class: "mono", text: t.id }),
      el("td", {}, el("span", { class: "tag role", text: t.role })),
      el("td", { class: "mono", text: `[${t.shape.join(", ")}] ${t.dtype}${t.layout === "strided" ? " strided" : ""}` }),
      el("td", { class: "num", text: fmt(t.stats.min) }), el("td", { class: "num", text: fmt(t.stats.max) }), el("td", { class: "num", text: fmt(t.stats.mean) }),
      el("td", { class: "num", text: `${t.stats.nan}/${t.stats.inf}` }),
      el("td", {}, t.values ? histogram(t.values) : ""),
      el("td", { class: "mono small", text: t.stats.checksum }));
  });
  out.append(el("h4", { text: "Tensors" }), el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, ["Tensor", "Role", "Shape", "Min", "Max", "Mean", "NaN/Inf", "Distribution", "Checksum"].map((h) => el("th", { text: h })))),
    el("tbody", {}, rows))));
  out.append(el("p", { class: "muted small", text: "Checksums hash the raw element bytes: the same manifest and seed always give the same checksums." }));
  if (maps.length) out.append(el("h4", { text: "Output maps" }), el("div", { class: "maps" }, maps), el("p", { class: "muted small", text: "Each pixel is one element: red positive, blue negative, white zero, black NaN or infinity." }));
  if (doc.diagnostics && doc.diagnostics.length) out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
}

function errorBar(rel, rtol) {
  const bar = el("div", { class: "errbar", title: `max rel error ${fmt(rel)} vs rtol ${fmt(rtol)}` });
  // log scale from 1e-9 to 1
  const pos = (x) => Math.max(0, Math.min(1, (Math.log10(Math.max(x, 1e-9)) + 9) / 9));
  const fill = el("span");
  fill.style.width = pos(rel) * 100 + "%";
  fill.style.background = rel > rtol ? "var(--err)" : "var(--ok)";
  const mark = el("i");
  mark.style.left = pos(rtol) * 100 + "%";
  bar.append(fill, mark);
  return bar;
}

function renderCompare(doc, out) {
  markLines(doc.diagnostics);
  const a = doc.attribution || { status: "unknown" };
  const marks = {};
  if (a.status === "localized" && a.operation) marks[a.operation] = "bad";
  drawGraph(marks);
  const tensors = doc.tensors || [];
  const failing = tensors.filter((t) => !t.pass).length;
  if (doc.status === "pass") {
    out.append(verdict("ok", "PASS", `Candidate '${doc.candidate}' matches reference '${doc.reference}' on all ${tensors.length} tensors (atol ${doc.tolerance.atol}, rtol ${doc.tolerance.rtol}).`, downloads("compare", doc)));
  } else if (doc.status === "fail") {
    out.append(verdict("fail", "FAIL", `${failing} of ${tensors.length} tensors differ beyond tolerance${a.status === "localized" ? `; the divergence starts at operation '${a.operation}' (highlighted in the graph)` : ""}.`, downloads("compare", doc)));
  } else {
    out.append(verdict("fail", "ERROR", "The comparison could not complete. See the diagnostics.", doc.workload ? downloads("compare", doc) : []));
  }
  if (tensors.length) {
    out.append(el("h4", { text: "Tensors" }), el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ["Tensor", "Role", "Result", "Mismatches", "Max abs error", "Max rel error", "vs rtol", "Worst element (reference vs candidate)"].map((h) => el("th", { text: h })))),
      el("tbody", {}, tensors.map((t) => el("tr", { class: t.pass ? "" : "fail" },
        el("td", { class: "mono", text: t.id }),
        el("td", {}, el("span", { class: "tag role", text: t.role })),
        el("td", {}, el("span", { class: "tag " + (t.pass ? "pass" : "fail"), text: t.pass ? "pass" : "fail" })),
        el("td", { class: "num", text: `${t.mismatches + t.non_finite_mismatches}/${t.count}` }),
        el("td", { class: "num", text: fmt(t.max_abs_error) }),
        el("td", { class: "num", text: fmt(t.max_rel_error) }),
        el("td", {}, errorBar(typeof t.max_rel_error === "number" ? t.max_rel_error : 1, doc.tolerance.rtol || 1e-9)),
        el("td", { class: "mono", text: t.worst ? `[${t.worst.index.join(", ")}] ${fmt(t.worst.reference, 6)} vs ${fmt(t.worst.candidate, 6)}` : "—" })))))));
  }
  if (a.facts && a.facts.length || a.hypotheses && a.hypotheses.length) {
    out.append(el("h4", { text: "Attribution" }), el("div", { class: "columns" },
      el("div", { class: "box facts" }, el("h5", { text: "Facts" }), el("ul", {}, (a.facts || []).map((f) => el("li", { text: f })))),
      el("div", { class: "box hyp" }, el("h5", { text: "Possible causes" }), (a.hypotheses || []).length ? el("ul", {}, a.hypotheses.map((h) => el("li", { text: h }))) : el("p", { class: "muted", text: "Unknown." }))));
  }
  out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
  out.append(el("h4", { text: "Reproduce" }), el("pre", { class: "code", text: doc.reproduce || "" }));
}

function renderFuzz(doc, out) {
  drawGraph({});
  const s = doc.summary || {};
  const total = (s.passed || 0) + (s.failed || 0) + (s.invalid || 0) + (s.errors || 0);
  const cls = doc.status === "pass" ? "ok" : "fail";
  out.append(verdict(cls, doc.status === "pass" ? "PASS" : "FAIL", `${total} generated cases in ${fmt(s.elapsed_ms)} ms: ${s.passed} passed, ${s.failed} failed, ${s.invalid} invalid, ${s.errors} errors.`, downloads("fuzz", doc)));
  const parts = [["passed", "var(--ok)"], ["failed", "var(--err)"], ["invalid", "#9aa5b1"], ["errors", "var(--warn)"]];
  out.append(el("div", { class: "stack" }, parts.map(([k, c]) => { const sp = el("span", { title: `${k}: ${s[k]}` }); sp.style.width = total ? (100 * (s[k] || 0)) / total + "%" : "0"; sp.style.background = c; return sp; })),
    el("div", { class: "legend" }, parts.map(([k, c]) => { const i = el("i"); i.style.background = c; return el("span", {}, i, `${k} ${s[k] || 0}`); })));
  if (doc.minimized) {
    const m = doc.minimized;
    out.append(el("h4", { text: "Minimized reproducer" }),
      el("p", {}, `The first failure was reduced in ${m.evaluations} evaluations to ${m.operations} operation(s): `, el("span", { class: "mono", text: m.tensors })),
      el("ul", {}, (m.steps || []).map((x) => el("li", { text: x }))),
      el("div", { class: "form-row" }, el("button", { class: "btn primary", onclick: () => { if (replaceManifest(m.manifest, "the minimized reproducer")) setStatus("Loaded the minimized reproducer into the editor. Compare it to see the failure."); } }, "Open in editor"),
        el("button", { class: "btn", onclick: () => download("minimized.json", m.manifest) }, "Download manifest")),
      el("pre", { class: "code", text: m.manifest }));
  }
  const failures = doc.failures || [];
  if (failures.length) {
    out.append(el("h4", { text: `Failing cases (${failures.length})` }), el("table", {},
      el("thead", {}, el("tr", {}, ["Case", "Codes", "First divergent op", "Mutation"].map((h) => el("th", { text: h })))),
      el("tbody", {}, failures.slice(0, 200).map((f) => el("tr", {},
        el("td", { class: "num", text: String(f.index) }), el("td", { class: "mono", text: f.codes.join(", ") }),
        el("td", { class: "mono", text: f.divergent_operation || "—" }), el("td", { class: "small", text: f.mutation }))))));
  }
  const inv = doc.invalid_codes || {};
  if (Object.keys(inv).length) out.append(el("h4", { text: "Invalid configurations" }), el("p", { class: "mono", text: Object.entries(inv).map(([k, v]) => `${k} ×${v}`).join("   ") }));
  out.append(el("h4", { text: "Reproduce" }), el("pre", { class: "code", text: doc.reproduce || "" }));
}

function sampleChart(samples, width = 520, height = 120) {
  const s = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Execution time per iteration" });
  if (!samples || !samples.length) return s;
  const max = Math.max(...samples) * 1.05, bw = width / samples.length;
  const sorted = [...samples].sort((a, b) => a - b), med = sorted[Math.floor(sorted.length / 2)];
  samples.forEach((v, i) => { const h = (v / max) * (height - 16); s.append(svg("rect", { x: i * bw + 0.3, y: height - h, width: Math.max(0.6, bw - 0.6), height: h, fill: "#0f766e", opacity: 0.7 })); });
  const y = height - (med / max) * (height - 16);
  s.append(svg("line", { x1: 0, x2: width, y1: y, y2: y, stroke: "#16191d", "stroke-dasharray": "4 3", "stroke-width": 1 }),
    svg("text", { x: 4, y: y - 4, "font-size": 11, fill: "#16191d" }, `median ${fmt(med)} ms`));
  return s;
}

function updateSets() {
  $("#baseline-count").textContent = `${state.baseline.length} run${state.baseline.length === 1 ? "" : "s"}`;
  $("#current-count").textContent = `${state.current.length} run${state.current.length === 1 ? "" : "s"}`;
  $("#regression-btn").disabled = !(state.baseline.length && state.current.length);
}

function renderBenchmark(doc, out) {
  drawGraph({});
  if (doc.status !== "ok") {
    out.append(verdict("fail", "FAILED", "The benchmark did not complete."), el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
    return;
  }
  const e = doc.timing_ms.execution;
  out.append(verdict((doc.diagnostics || []).length ? "warn" : "ok", "MEASURED", `'${doc.workload.name}' on '${doc.backend}': median ${fmt(e.median)} ms over ${e.count} iterations (CV ${fmt(e.cv)}).`, [
    el("button", { class: "btn small", onclick: () => { state.baseline.push(doc); updateSets(); setStatus("Added to baseline."); } }, "+ Baseline"),
    el("button", { class: "btn small", onclick: () => { state.current.push(doc); updateSets(); setStatus("Added to current."); } }, "+ Current"),
    ...downloads("benchmark", doc)]));
  const row = (label, s) => el("tr", {}, el("td", { text: label }), ...["median", "mean", "min", "max", "p10", "p90", "mad", "cv"].map((k) => el("td", { class: "num", text: fmt(s[k]) })));
  out.append(el("h4", { text: "Timing (ms)" }), el("table", {},
    el("thead", {}, el("tr", {}, ["Metric", "Median", "Mean", "Min", "Max", "p10", "p90", "MAD", "CV"].map((h) => el("th", { text: h })))),
    el("tbody", {}, row("execution", e), row("end-to-end", doc.timing_ms.end_to_end))));
  out.append(el("h4", { text: "Execution time per iteration" }), sampleChart(doc.samples_ms.execution));
  out.append(el("dl", { class: "kv" },
    el("dt", { text: "Cold start" }), el("dd", { text: fmt(doc.timing_ms.cold_start) + " ms" }),
    el("dt", { text: "Tensor storage" }), el("dd", { text: doc.memory.tensor_bytes + " bytes" }),
    el("dt", { text: "Peak RSS" }), el("dd", { text: doc.memory.peak_rss_kib + " KiB" }),
    el("dt", { text: "Environment" }), el("dd", { text: `${doc.environment.compiler} · ${doc.environment.build_type} · ${doc.environment.cpu_model}` })));
  if (doc.diagnostics && doc.diagnostics.length) out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
}

function renderRegression(doc, out) {
  const map = { "no-change": ["ok", "NO CHANGE"], improvement: ["ok", "IMPROVEMENT"], "possible-regression": ["warn", "POSSIBLE REGRESSION"], regression: ["fail", "REGRESSION"], "not-comparable": ["fail", "NOT COMPARABLE"] };
  const [cls, badge] = map[doc.status] || ["warn", doc.status];
  const sign = doc.change_percent >= 0 ? "+" : "";
  out.append(verdict(cls, badge, doc.status === "not-comparable" ? "These benchmarks cannot be compared." :
    `Median ${fmt(doc.baseline_median_ms)} ms → ${fmt(doc.current_median_ms)} ms (${sign}${fmt(doc.change_percent, 3)}%), ${doc.baseline_runs} vs ${doc.current_runs} runs.`, downloads("regression", doc)));
  out.append(el("dl", { class: "kv" },
    el("dt", { text: "Threshold" }), el("dd", { text: doc.options.threshold_percent + " %" }),
    el("dt", { text: "Noise bound" }), el("dd", { text: fmt(doc.noise_ms) + " ms" }),
    el("dt", { text: "Beyond noise" }), el("dd", { text: doc.significant ? "yes" : "no" }),
    el("dt", { text: "Noise estimate" }), el("dd", { text: doc.method })));
  if (doc.condition_differences && doc.condition_differences.length) out.append(el("h4", { text: "Conditions differ" }), el("ul", {}, doc.condition_differences.map((x) => el("li", { text: x }))));
  if (doc.recommendations && doc.recommendations.length) out.append(el("h4", { text: "Further investigation recommended" }), el("ul", {}, doc.recommendations.map((x) => el("li", { text: x }))));
  out.append(el("h4", { text: "Diagnostics" }), diagnosticsList(doc.diagnostics));
}

function clearSet(name) {
  const n = state[name].length;
  if (n === 0) return;
  if (!window.confirm(`Clear the ${n} ${name} run${n === 1 ? "" : "s"}? They cannot be recovered.`)) return;
  state[name] = [];
  updateSets();
  setStatus(`Cleared the ${name} runs.`);
}
$("#clear-baseline").addEventListener("click", () => clearSet("baseline"));
$("#clear-current").addEventListener("click", () => clearSet("current"));
$("#regression-btn").addEventListener("click", async () => {
  setStatus("Checking for regression…", true);
  try {
    const res = await api("/api/regression", { baseline: state.baseline, current: state.current });
    setStatus("Regression check finished.");
    state.last = { kind: "regression", result: res.result };
    render("regression", res.result);
  } catch (e) {
    setStatus("Regression check failed.");
    $("#result").replaceChildren(el("div", { class: "errorbox", text: e.message }));
  }
});
$("#help-link").addEventListener("click", (e) => { e.preventDefault(); $("#help-dialog").showModal(); });

// ---------------------------------------------------------------- Start

async function start() {
  setStatus("Connecting…", true);
  try {
    state.info = await api("/api/info");
  } catch (e) {
    setStatus("");
    $("#result").replaceChildren(el("div", { class: "errorbox", text: "Cannot reach the AIXRay server: " + e.message }));
    return;
  }
  state.backends = (state.info.backends && state.info.backends.backends) || [];
  $("#version").textContent = state.info.version;
  $$("select[data-backends]").forEach(backendOptions);
  $$(".fault-fields").forEach(faultFields);
  $$(".tab-panel").forEach((p) => {
    refreshFaultVisibility(p);
    $$('select[data-field="backend"], select[data-field="candidate"]', p).forEach((s) => s.addEventListener("change", () => refreshFaultVisibility(p)));
  });
  const select = $("#example-select");
  select.append(el("option", { value: "", text: "Load example…" }));
  for (const [kind, label] of [["example", "Examples"], ["regression fixture", "Regression fixtures"]]) {
    const group = el("optgroup", { label });
    state.info.examples.filter((x) => x.kind === kind).forEach((x) => group.append(el("option", { value: x.name, text: x.name })));
    if (group.children.length) select.append(group);
  }
  select.addEventListener("change", () => {
    const ex = state.info.examples.find((x) => x.name === select.value);
    if (ex && replaceManifest(ex.manifest, `the example ${ex.name}`)) setStatus(`Loaded ${ex.name}.`);
    select.value = "";
  });
  const first = state.info.examples.find((x) => x.name === "mlp_block") || state.info.examples[0];
  if (first) setManifest(first.manifest);
  updateSets();
  setStatus("Ready. Choose an action on the right (Ctrl/Cmd+Enter runs the current tab).");
  $("#result").replaceChildren(el("div", { class: "empty", text: "Results appear here." }));
}

start();
