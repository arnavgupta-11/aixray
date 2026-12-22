// aixray command-line interface.
//
// Exit codes:
//   0  success
//   1  the command found a problem: invalid workload, failed run or
//      comparison, fuzzing failures, a performance regression (or, with
//      --strict, any warning)
//   2  command-line usage error, or an output file could not be written

#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/benchmark.hpp"
#include "aixray/comparison.hpp"
#include "aixray/execution.hpp"
#include "aixray/fuzzing.hpp"
#include "aixray/manifest.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/report.hpp"
#include "aixray/run_report.hpp"

#ifndef AIXRAY_VERSION
#define AIXRAY_VERSION "unknown"
#endif

namespace {

using namespace aixray;

constexpr int kExitOk = 0;
constexpr int kExitFailed = 1;
constexpr int kExitUsage = 2;

void print_usage(std::ostream& out) {
  out << "aixray " AIXRAY_VERSION
         " - portable AI workload validation, differential testing, fuzzing and\n"
         "performance regression diagnosis\n"
         "\n"
         "usage: aixray <command> [options]\n"
         "\n"
         "commands:\n"
         "  validate <manifest>    Check schema, graph and operation contracts (--backend: also capabilities).\n"
         "  run <manifest>         Execute on one backend and summarize every tensor.\n"
         "  compare <manifest>     Run a reference and a candidate backend and compare them tensor by tensor,\n"
         "                         or compare two saved runs (--reference-run, --candidate-run).\n"
         "  fuzz <manifest>        Generate variants (shapes, values), compare each, minimize the first failure.\n"
         "  benchmark <manifest>   Measure cold start, execution and end-to-end time with warm-up and repeats.\n"
         "  regression             Compare two benchmark files (--baseline, --current).\n"
         "  report <result.json>   Render any AIXRay result file as a Markdown report.\n"
         "  backends               List backends and their capabilities.\n"
         "  version | help\n"
         "\n"
         "common options:\n"
         "  --format=text|json     Output format (default text).\n"
         "  --output=FILE          Write the full JSON result (report: the Markdown) to FILE.\n"
         "  --strict               Treat warnings as failures.\n"
         "  --plugin=LIB.so        Load a backend plugin (repeatable). Plugins run with full privileges.\n"
         "\n"
         "backend selection:\n"
         "  --backend=NAME         validate, run, benchmark (default cpu).\n"
         "  --reference=NAME       compare, fuzz (default cpu).\n"
         "  --candidate=NAME       compare, fuzz (default cpu-fast).\n"
         "  --inject=FAULT         Mock backend fault: none, perturb, nan, remainder-bug, fail, delay,\n"
         "                         nondeterministic. Implies the mock backend when no backend is named.\n"
         "  --target=OP            Operation the fault applies to (default: the first one).\n"
         "  --magnitude=X          Relative error for perturb/nondeterministic (default 1e-3).\n"
         "  --delay-us=N           Microseconds per targeted operation for delay (default 1000).\n"
         "\n"
         "compare:   --atol=X --rtol=X (override the manifest)  --repeat=N (detect nondeterminism)\n"
         "           --reference-run=FILE --candidate-run=FILE  --save-failure=DIR\n"
         "fuzz:      --cases=N (100) --seed=N (0) --max-dim=N (32) --no-shapes --no-values --no-minimize\n"
         "           --atol=X --rtol=X  --save-dir=DIR\n"
         "benchmark: --warmup=N (10) --iterations=N (100)\n"
         "regression: --baseline=FILE --current=FILE (each repeatable; 3+ runs per side for a definitive verdict)\n"
         "           --threshold=PERCENT (5) --noise-factor=K (3)\n"
         "run:       --values (include tensor values in --format=json output)\n"
         "\n"
         "exit codes: 0 ok, 1 problem found, 2 usage error.  Docs: docs/ in the repository.\n";
}

int usage_error(const std::string& message) {
  std::cerr << "aixray: " << message << "\n(run `aixray help` for usage)\n";
  return kExitUsage;
}

// ---------------------------------------------------------------------------
// Options

struct Options {
  std::optional<std::string> file;
  std::map<std::string, std::string> values;  // --name=value options, without the dashes
  std::set<std::string> flags;                // boolean options
  std::vector<std::string> plugins;
  std::map<std::string, std::vector<std::string>> multi;  // repeatable options

  bool has(const std::string& name) const { return values.contains(name); }
  std::string get(const std::string& name, const std::string& fallback = "") const {
    auto it = values.find(name);
    return it == values.end() ? fallback : it->second;
  }
  bool flag(const std::string& name) const { return flags.contains(name); }
};

const std::set<std::string> kBackendOptionNames{"inject", "target", "magnitude", "delay-us"};

std::optional<Options> parse_options(const std::vector<std::string_view>& args, std::string_view command,
                                     const std::set<std::string>& value_names, const std::set<std::string>& flag_names,
                                     bool needs_file, std::string& error) {
  Options o;
  std::set<std::string> values = value_names;
  values.insert({"format", "output", "plugin"});
  std::set<std::string> flags = flag_names;
  flags.insert("strict");
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg.starts_with("--")) {
      std::string name(arg.substr(2));
      std::optional<std::string> value;
      if (const auto eq = name.find('='); eq != std::string::npos) {
        value = name.substr(eq + 1);
        name = name.substr(0, eq);
      }
      if (flags.contains(name) && !value) {
        o.flags.insert(name);
      } else if (values.contains(name)) {
        if (!value) {
          if (i + 1 >= args.size()) {
            error = "--" + name + " requires a value";
            return std::nullopt;
          }
          value = std::string(args[++i]);
        }
        if (name == "plugin") {
          o.plugins.push_back(*value);
        } else if (name == "baseline" || name == "current") {
          o.multi[name].push_back(*value);
        } else {
          o.values[name] = *value;
        }
      } else {
        error = "unknown option '--" + name + "' for " + std::string(command);
        return std::nullopt;
      }
    } else if (o.file) {
      error = std::string(command) + " takes one file argument";
      return std::nullopt;
    } else {
      o.file = std::string(arg);
    }
  }
  if (needs_file && !o.file) {
    error = std::string(command) + " requires a file argument";
    return std::nullopt;
  }
  const std::string format = o.get("format", "text");
  if (format != "text" && format != "json" && !(command == "report" && format == "markdown")) {
    error = "--format must be text or json, got '" + format + "'";
    return std::nullopt;
  }
  return o;
}

// Option values must be the whole argument: no leading spaces, signs or
// trailing text. Tolerances and thresholds must also be finite, because an
// infinite tolerance would make every comparison pass.
std::optional<double> parse_double(const Options& o, const std::string& name, std::string& error) {
  if (!o.has(name)) return std::nullopt;
  const std::string text = o.get(name);
  double v = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec == std::errc{} && end == text.data() + text.size() && std::isfinite(v) && v >= 0) return v;
  error = "--" + name + " must be a finite, non-negative number, got '" + text + "'";
  return std::nullopt;
}

std::optional<long long> parse_int(const Options& o, const std::string& name, long long fallback, long long min,
                                   std::string& error) {
  if (!o.has(name)) return fallback;
  const std::string text = o.get(name);
  long long v = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec == std::errc{} && end == text.data() + text.size() && v >= min) return v;
  error = "--" + name + " must be an integer >= " + std::to_string(min) + ", got '" + text + "'";
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Shared helpers

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.6g", v);
  return buf;
}

std::string pad(std::string s, std::size_t n) { return s.size() < n ? s + std::string(n - s.size(), ' ') : s; }

std::string plural(std::size_t n, std::string_view word) {
  return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s");
}

std::size_t count(const std::vector<Diagnostic>& ds, Severity s) {
  std::size_t n = 0;
  for (const auto& d : ds) n += d.severity == s ? 1 : 0;
  return n;
}

bool has_errors(const std::vector<Diagnostic>& ds) { return count(ds, Severity::Error) > 0; }

void print_diagnostics(const std::string& source, const std::vector<Diagnostic>& ds) {
  for (const auto& d : ds) std::cout << format_text(d, source);
  if (!ds.empty()) std::cout << "\n";
}

std::string diagnostics_json(const std::vector<Diagnostic>& ds) {
  std::string out = "[";
  for (std::size_t i = 0; i < ds.size(); ++i) out += (i > 0 ? "," : "") + to_json(ds[i]);
  return out + "]";
}

std::string list_json(const std::vector<std::string>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) out += (i > 0 ? "," : "") + json::quote(v[i]);
  return out + "]";
}

bool write_file(const std::filesystem::path& path, const std::string& text) {
  std::error_code ec;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  return static_cast<bool>(out);
}

int write_failed(const std::string& path) {
  std::cerr << "aixray: cannot write '" << path << "'\n";
  return kExitUsage;
}

std::string op_signature(const Operation& op) {
  std::string s = std::string(to_string(op.type)) + "(";
  for (std::size_t i = 0; i < op.inputs.size(); ++i) s += (i > 0 ? ", " : "") + op.inputs[i];
  if (op.type == OpType::Softmax || op.type == OpType::LayerNorm) {
    s += "; axis=" + std::to_string(op.attributes.axis);
    if (op.type == OpType::LayerNorm) s += ", epsilon=" + json::format_number(op.attributes.epsilon);
  }
  s += ") -> ";
  for (std::size_t i = 0; i < op.outputs.size(); ++i) s += (i > 0 ? ", " : "") + op.outputs[i];
  return s;
}

std::string tensor_list(const Workload& w, const std::vector<std::string>& ids) {
  std::string s;
  for (const auto& id : ids) {
    const TensorDescriptor& t = *w.find_tensor(id);
    s += (s.empty() ? "" : ", ") + t.id + " " + format_shape(t.shape) + " " + std::string(to_string(t.dtype));
    if (t.layout == Layout::Strided) s += " strides=" + format_shape(t.strides);
  }
  return s.empty() ? "(none)" : s;
}

std::string init_brief(const InitSpec& spec) {
  switch (spec.kind) {
    case InitKind::Uniform:
      return "uniform(" + json::format_number(spec.low) + ", " + json::format_number(spec.high) + ")";
    case InitKind::Normal:
      return "normal(" + json::format_number(spec.mean) + ", " + json::format_number(spec.stddev) + ")";
    case InitKind::Constant: return "constant(" + json::format_number(spec.value) + ")";
  }
  return "?";
}

// Builds the registry (with plugins) and creates backends, reporting
// AXR-401/410/411 as diagnostics.
class BackendFactoryContext {
 public:
  explicit BackendFactoryContext(const Options& o) : options_(o), registry_(BackendRegistry::with_builtin_backends()) {
    for (const auto& path : o.plugins) {
      try {
        registry_.load_plugin(path);
      } catch (const std::exception& e) {
        auto& d = diagnostics.report(codes::kPluginLoadFailed, e.what());
        d.hint = "build the plugin against the same AIXRay headers and compiler; see docs/backend-api.md";
      }
    }
  }

  // Backend options from --inject/--target/--magnitude/--delay-us.
  BackendOptions fault_options() const {
    BackendOptions b;
    if (options_.has("inject")) b["inject"] = options_.get("inject");
    if (options_.has("target")) b["target"] = options_.get("target");
    if (options_.has("magnitude")) b["magnitude"] = options_.get("magnitude");
    if (options_.has("delay-us")) b["delay_us"] = options_.get("delay-us");
    return b;
  }

  std::unique_ptr<Backend> create(const std::string& name, const BackendOptions& options) {
    try {
      auto backend = registry_.create(name, options);
      if (!backend) {
        auto& d = diagnostics.report(codes::kUnknownBackend, "No backend named '" + name + "' is available");
        d.expected = registry_.names();
        d.received = {name};
        d.hint = "run `aixray backends` to list them; load others with --plugin";
      }
      return backend;
    } catch (const std::exception& e) {
      auto& d = diagnostics.report(codes::kInvalidBackendOption, "Backend '" + name + "': " + e.what());
      d.hint = "fault-injection options (--inject, --target, --magnitude, --delay-us) apply to the mock backend";
      return nullptr;
    }
  }

  const BackendRegistry& registry() const { return registry_; }
  Diagnostics diagnostics;

 private:
  const Options& options_;
  BackendRegistry registry_;
};

// The single-backend name for validate/run/benchmark: --inject implies mock.
std::string single_backend_name(const Options& o, const char* fallback) {
  if (o.has("backend")) return o.get("backend");
  return o.has("inject") ? "mock" : fallback;
}

// Options to pass to the single backend: fault options only for mock/plugins.
BackendOptions options_for(const std::string& name, const BackendFactoryContext& ctx) {
  return name == "cpu" || name == "cpu-fast" ? BackendOptions{} : ctx.fault_options();
}

std::string backend_flags(const Options& o) {
  std::string s;
  for (const char* key : {"inject", "target", "magnitude", "delay-us"}) {
    if (o.has(key)) s += " --" + std::string(key) + "=" + o.get(key);
  }
  for (const auto& p : o.plugins) s += " --plugin=" + p;
  return s;
}

// ---------------------------------------------------------------------------
// validate

int cmd_validate(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "validate",
      [] {
        auto s = kBackendOptionNames;
        s.insert("backend");
        return s;
      }(),
      {}, true, error);
  if (!o) return usage_error(error);
  const std::string& source = *o->file;

  BackendFactoryContext ctx(*o);
  ValidationResult result;
  std::unique_ptr<Backend> backend;
  const bool with_backend = o->has("backend") || o->has("inject");
  if (with_backend) {
    const std::string name = single_backend_name(*o, "cpu");
    backend = ctx.create(name, options_for(name, ctx));
  }
  if (!ctx.diagnostics.has_errors())
    result = validate_workload_file(source, backend ? &backend->capabilities() : nullptr);
  Diagnostics all;
  all.append(ctx.diagnostics.items());
  all.append(result.diagnostics);
  const auto& diags = all.items();
  const bool failed = !result.ok() || has_errors(diags) || (o->flag("strict") && count(diags, Severity::Warning) > 0);

  if (o->get("format") == "json") {
    std::string out = "{\"format\":\"aixray.validate.v1\",\"version\":" + json::quote(AIXRAY_VERSION);
    out += ",\"file\":" + json::quote(source);
    out += ",\"backend\":" + (backend ? json::quote(backend->capabilities().name) : std::string("null"));
    out += std::string(",\"valid\":") + (failed ? "false" : "true");
    out += ",\"diagnostics\":" + diagnostics_json(diags);
    if (result.workload) {
      const Workload& w = *result.workload;
      std::vector<std::string> order;
      for (const std::size_t i : w.execution_order) order.push_back(w.operations[i].id);
      out += ",\"workload\":{\"name\":" + json::quote(w.name) + ",\"schema_version\":" + json::quote(w.schema_version) +
             ",\"seed\":" + std::to_string(w.seed) + ",\"fingerprint\":" + json::quote(workload_fingerprint(w)) +
             ",\"tensor_count\":" + std::to_string(w.tensors.size()) +
             ",\"operation_count\":" + std::to_string(w.operations.size()) + ",\"inputs\":" + list_json(w.inputs) +
             ",\"outputs\":" + list_json(w.outputs) + std::string(",\"outputs_inferred\":") +
             (w.outputs_declared ? "false" : "true") + ",\"execution_order\":" + list_json(order) +
             ",\"atol\":" + json::format_number(w.tolerance.atol) +
             ",\"rtol\":" + json::format_number(w.tolerance.rtol) + "}";
    } else {
      out += ",\"workload\":null";
    }
    std::cout << out << "}\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, diags);
  if (failed) {
    std::cout << source << ": invalid (" << plural(count(diags, Severity::Error), "error") << ", "
              << plural(count(diags, Severity::Warning), "warning") << ")\n";
    return kExitFailed;
  }
  const Workload& w = *result.workload;
  std::cout << source << ": valid (" << plural(w.operations.size(), "operation") << ", "
            << plural(w.tensors.size(), "tensor") << ", " << plural(count(diags, Severity::Warning), "warning")
            << ")\n";
  std::cout << "  workload:  " << w.name << " (schema " << w.schema_version << ", seed " << w.seed << ")\n";
  std::cout << "  inputs:    " << tensor_list(w, w.inputs) << "\n";
  std::cout << "  outputs:   " << tensor_list(w, w.outputs) << (w.outputs_declared ? "" : "  (inferred)") << "\n";
  for (std::size_t k = 0; k < w.execution_order.size(); ++k) {
    const Operation& op = w.operations[w.execution_order[k]];
    std::cout << (k == 0 ? "  order:     " : "             ") << k + 1 << ". " << op.id << ": " << op_signature(op)
              << "\n";
  }
  std::cout << "  checks:    atol=" << json::format_number(w.tolerance.atol)
            << " rtol=" << json::format_number(w.tolerance.rtol) << "\n";
  std::cout << "  contracts: ok\n";
  if (backend) std::cout << "  backend:   '" << backend->capabilities().name << "' supports this workload\n";
  return kExitOk;
}

// ---------------------------------------------------------------------------
// run

int cmd_run(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "run",
      [] {
        auto s = kBackendOptionNames;
        s.insert("backend");
        return s;
      }(),
      {"values"}, true, error);
  if (!o) return usage_error(error);
  const std::string& source = *o->file;
  const std::string backend_name = single_backend_name(*o, "cpu");

  BackendFactoryContext ctx(*o);
  RunResult result;
  result.backend = backend_name;
  std::optional<Workload> workload;
  std::unique_ptr<Backend> backend =
      ctx.diagnostics.has_errors() ? nullptr : ctx.create(backend_name, options_for(backend_name, ctx));
  result.diagnostics = ctx.diagnostics.items();
  if (backend) {
    ManifestResult parsed = load_manifest(source);
    if (parsed.workload) {
      workload = std::move(parsed.workload);
      result = run_workload(*workload, *backend);
      Diagnostics merged;
      merged.append(parsed.diagnostics);
      merged.append(result.diagnostics);
      result.diagnostics = merged.items();
    } else {
      result.diagnostics = parsed.diagnostics;
    }
  }
  const bool failed = !result.ok() || (o->flag("strict") && count(result.diagnostics, Severity::Warning) > 0);
  const Workload* w = workload ? &*workload : nullptr;

  if (o->has("output") && !write_file(o->get("output"), run_report_json(source, w, result, {true, true}) + "\n")) {
    return write_failed(o->get("output"));
  }
  if (o->get("format") == "json") {
    std::cout << run_report_json(source, w, result, {o->flag("values"), true}) << "\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, result.diagnostics);
  if (!result.executed || w == nullptr) {
    std::cout << source << ": not run (" << plural(count(result.diagnostics, Severity::Error), "error") << ")\n";
    return kExitFailed;
  }
  const auto& caps = backend->capabilities();
  std::cout << source << ": " << (failed ? "completed with problems" : "ok") << " on backend '" << caps.name << "' ("
            << caps.kind << ")\n";
  std::cout << "  workload:  " << w->name << " (seed " << w->seed << ")\n";
  std::size_t width = 0, type_width = 0, init_width = 0;
  for (std::size_t i = 0; i < w->tensors.size(); ++i) {
    const auto& t = w->tensors[i];
    width = std::max(width, t.id.size());
    type_width = std::max(type_width, format_shape(t.shape).size() + 1 + to_string(t.dtype).size());
    if (role_of(*w, i) == TensorRole::Input) init_width = std::max(init_width, init_brief(t.init).size());
  }
  for (const TensorRole role : {TensorRole::Input, TensorRole::Intermediate, TensorRole::Output}) {
    bool header = false;
    for (std::size_t i = 0; i < w->tensors.size(); ++i) {
      if (role_of(*w, i) != role) continue;
      if (!header) {
        std::cout << "  " << to_string(role) << "s:\n";
        header = true;
      }
      const TensorDescriptor& t = w->tensors[i];
      const TensorStats s = compute_stats(result.tensors[i]);
      std::string line = "    " + pad(t.id, width) + "  " +
                         pad(format_shape(t.shape) + " " + std::string(to_string(t.dtype)), type_width);
      line += "  " + pad(role == TensorRole::Input ? init_brief(t.init) : "", init_width);
      line += "  min " + pad(num(s.min), 12) + " max " + pad(num(s.max), 12) + " mean " + pad(num(s.mean), 12);
      if (s.nan_count + s.inf_count > 0)
        line += "  nan " + std::to_string(s.nan_count) + "  inf " + std::to_string(s.inf_count);
      std::cout << line << " checksum " << s.checksum << "\n";
    }
  }
  std::cout << "  timing:    inputs " << num(result.input_generation_ms) << " ms, execution "
            << num(result.execution_ms) << " ms (single run; use `aixray benchmark` to measure)\n";
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: aixray run " << source << " --backend=" << caps.name << backend_flags(*o) << "\n";
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// compare

void print_comparison(const ComparisonResult& r, const Workload& w) {
  if (r.tensors.empty()) return;
  std::size_t width = 6;
  for (const auto& t : r.tensors) width = std::max(width, t.id.size());
  std::cout << "  " << pad("tensor", width) << "  " << pad("role", 12) << "  " << pad("result", 6) << "  "
            << pad("mismatches", 14) << "  " << pad("max abs err", 12) << "  " << pad("max rel err", 12)
            << "  worst (reference vs candidate)\n";
  for (const auto& t : r.tensors) {
    std::string worst = "-";
    if (!t.worst_index.empty())
      worst = format_shape(t.worst_index) + " " + num(t.worst_reference) + " vs " + num(t.worst_candidate);
    std::cout << "  " << pad(t.id, width) << "  " << pad(std::string(to_string(t.role)), 12) << "  "
              << pad(t.pass() ? "pass" : "FAIL", 6) << "  "
              << pad(std::to_string(t.mismatches + t.non_finite_mismatches) + "/" + std::to_string(t.count), 14) << "  "
              << pad(num(t.max_abs_error), 12) << "  " << pad(num(t.max_rel_error), 12) << "  " << worst << "\n";
  }
  const Attribution& a = r.attribution;
  if (a.status == Attribution::Status::Localized) {
    const Operation* op = nullptr;
    for (const auto& x : w.operations) {
      if (x.id == a.operation) op = &x;
    }
    std::cout << "\n  attribution: divergence starts at '" << a.operation << "'"
              << (op ? " (" + op_signature(*op) + ")" : "") << "\n";
  } else if (a.status == Attribution::Status::Unknown) {
    std::cout << "\n  attribution: unknown\n";
  }
  if (!a.facts.empty()) {
    std::cout << "  facts:\n";
    for (const auto& f : a.facts) std::cout << "    - " << f << "\n";
  }
  if (!a.hypotheses.empty()) {
    std::cout << "  possible causes (hypotheses, not verified):\n";
    for (const auto& h : a.hypotheses) std::cout << "    - " << h << "\n";
  }
}

int cmd_compare(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "compare",
      [] {
        auto s = kBackendOptionNames;
        s.insert(
            {"reference", "candidate", "atol", "rtol", "repeat", "reference-run", "candidate-run", "save-failure"});
        return s;
      }(),
      {}, true, error);
  if (!o) return usage_error(error);
  const auto atol = parse_double(*o, "atol", error);
  const auto rtol = parse_double(*o, "rtol", error);
  const auto repeat = parse_int(*o, "repeat", 1, 1, error);
  if (!error.empty()) return usage_error(error);
  const bool from_files = o->has("reference-run") || o->has("candidate-run");
  if (from_files && !(o->has("reference-run") && o->has("candidate-run"))) {
    return usage_error("--reference-run and --candidate-run must be given together");
  }

  const std::string& source = *o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  ComparisonResult result;
  std::string reproduce = "aixray compare " + source;
  if (!manifest.ok()) {
    result.diagnostics = manifest.diagnostics;
  } else {
    const Workload& w = *manifest.workload;
    Tolerance tol = w.tolerance;
    if (atol) tol.atol = *atol;
    if (rtol) tol.rtol = *rtol;
    if (atol) reproduce += " --atol=" + o->get("atol");
    if (rtol) reproduce += " --rtol=" + o->get("rtol");
    if (from_files) {
      Diagnostics diag;
      std::string ref_name, cand_name;
      auto ref = load_run_tensors(o->get("reference-run"), w, diag, &ref_name);
      auto cand = load_run_tensors(o->get("candidate-run"), w, diag, &cand_name);
      if (ref && cand) {
        result = compare_tensors(w, *ref, *cand, tol);
      } else {
        result.diagnostics = diag.items();
      }
      result.reference_backend = ref_name.empty() ? "file" : ref_name;
      result.candidate_backend = cand_name.empty() ? "file" : cand_name;
      reproduce += " --reference-run=" + o->get("reference-run") + " --candidate-run=" + o->get("candidate-run");
    } else {
      BackendFactoryContext ctx(*o);
      const std::string ref_name = o->get("reference", "cpu");
      const std::string cand_name = o->get("candidate", o->has("inject") ? "mock" : "cpu-fast");
      auto ref = ctx.create(ref_name, {});
      auto cand = ctx.create(cand_name, options_for(cand_name, ctx));
      reproduce += " --reference=" + ref_name + " --candidate=" + cand_name + backend_flags(*o);
      if (*repeat > 1) reproduce += " --repeat=" + std::to_string(*repeat);
      if (ref && cand && !ctx.diagnostics.has_errors()) {
        CompareOptions co;
        co.tolerance = tol;
        co.repeat = static_cast<int>(*repeat);
        result = compare_backends(w, *ref, *cand, co);
      } else {
        result.diagnostics = ctx.diagnostics.items();
      }
      result.reference_backend = ref_name;
      result.candidate_backend = cand_name;
    }
    result.tolerance = tol;
  }

  const bool failed = !result.pass() || (o->flag("strict") && count(result.diagnostics, Severity::Warning) > 0);
  const std::string doc = manifest.workload ? comparison_json(source, *manifest.workload, result, reproduce) : "";
  if (o->has("output") && manifest.workload && !write_file(o->get("output"), doc + "\n"))
    return write_failed(o->get("output"));

  std::vector<std::string> saved;
  if (o->has("save-failure") && failed && manifest.workload && result.executed) {
    const Workload& w = *manifest.workload;
    const std::filesystem::path dir =
        std::filesystem::path(o->get("save-failure")) / (w.name + "-seed" + std::to_string(w.seed));
    auto parsed = json::parse(doc);
    std::string err;
    const auto md = parsed.value ? markdown_report(*parsed.value, err) : std::nullopt;
    const std::string replay = "aixray compare " + (dir / "manifest.json").string() +
                               " --reference=" + result.reference_backend + " --candidate=" + result.candidate_backend +
                               backend_flags(*o);
    if (!write_file(dir / "manifest.json", to_manifest_json(w)) || !write_file(dir / "compare.json", doc + "\n") ||
        !write_file(dir / "report.md", md.value_or("")) ||
        !write_file(dir / "replay.sh", "#!/bin/sh\n" + replay + "\n")) {
      return write_failed(dir.string());
    }
    saved = {(dir / "manifest.json").string(), (dir / "compare.json").string(), (dir / "report.md").string(),
             (dir / "replay.sh").string()};
  }

  if (o->get("format") == "json") {
    std::cout << (doc.empty() ? "{\"format\":\"aixray.compare.v1\",\"status\":\"error\",\"diagnostics\":" +
                                    diagnostics_json(result.diagnostics) + "}"
                              : doc)
              << "\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, result.diagnostics);
  if (!manifest.workload) {
    std::cout << source << ": not compared (invalid manifest)\n";
    return kExitFailed;
  }
  std::cout << source << ": "
            << (result.pass()     ? "PASS"
                : result.executed ? "FAIL"
                                  : "ERROR")
            << "  reference '" << result.reference_backend << "' vs candidate '" << result.candidate_backend
            << "'  (atol=" << json::format_number(result.tolerance.atol)
            << ", rtol=" << json::format_number(result.tolerance.rtol) << ")\n";
  print_comparison(result, *manifest.workload);
  if (!saved.empty()) {
    std::cout << "\n  saved failure:\n";
    for (const auto& s : saved) std::cout << "    " << s << "\n";
  }
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// fuzz

int cmd_fuzz(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "fuzz",
      [] {
        auto s = kBackendOptionNames;
        s.insert({"reference", "candidate", "cases", "seed", "max-dim", "atol", "rtol", "save-dir"});
        return s;
      }(),
      {"no-shapes", "no-values", "no-minimize"}, true, error);
  if (!o) return usage_error(error);
  FuzzOptions fo;
  const auto cases = parse_int(*o, "cases", 100, 1, error);
  const auto seed = parse_int(*o, "seed", 0, 0, error);
  const auto max_dim = parse_int(*o, "max-dim", 32, 1, error);
  const auto atol = parse_double(*o, "atol", error);
  const auto rtol = parse_double(*o, "rtol", error);
  if (!error.empty()) return usage_error(error);
  fo.cases = static_cast<int>(*cases);
  fo.seed = static_cast<std::uint64_t>(*seed);
  fo.max_dim = *max_dim;
  fo.vary_shapes = !o->flag("no-shapes");
  fo.vary_values = !o->flag("no-values");
  fo.minimize = !o->flag("no-minimize");

  const std::string& source = *o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  if (!manifest.ok()) {
    print_diagnostics(source, manifest.diagnostics);
    std::cout << source << ": not fuzzed (invalid manifest)\n";
    return kExitFailed;
  }
  const Workload& base = *manifest.workload;
  if (atol || rtol) {
    Tolerance t = base.tolerance;
    if (atol) t.atol = *atol;
    if (rtol) t.rtol = *rtol;
    fo.tolerance = t;
  }

  BackendFactoryContext ctx(*o);
  const std::string ref_name = o->get("reference", "cpu");
  const std::string cand_name = o->get("candidate", o->has("inject") ? "mock" : "cpu-fast");
  auto ref = ctx.create(ref_name, {});
  auto cand = ctx.create(cand_name, options_for(cand_name, ctx));
  if (!ref || !cand || ctx.diagnostics.has_errors()) {
    print_diagnostics(source, ctx.diagnostics.items());
    return kExitFailed;
  }

  std::string reproduce = "aixray fuzz " + source + " --reference=" + ref_name + " --candidate=" + cand_name +
                          backend_flags(*o) + " --cases=" + std::to_string(fo.cases) +
                          " --seed=" + std::to_string(fo.seed) + " --max-dim=" + std::to_string(fo.max_dim);
  if (!fo.vary_shapes) reproduce += " --no-shapes";
  if (!fo.vary_values) reproduce += " --no-values";

  const FuzzReport report = run_fuzz(base, *ref, *cand, fo);

  std::map<int, std::string> saved;
  if (o->has("save-dir")) {
    const std::filesystem::path dir = o->get("save-dir");
    for (std::size_t i = 0; i < report.failures.size() && i < 20; ++i) {
      char name[32];
      std::snprintf(name, sizeof name, "case-%04d.json", report.failures[i].index);
      if (!write_file(dir / name, to_manifest_json(report.failures[i].workload)))
        return write_failed((dir / name).string());
      saved[report.failures[i].index] = (dir / name).string();
    }
    if (report.minimized) {
      if (!write_file(dir / "minimized.json", to_manifest_json(report.minimized->workload)))
        return write_failed(dir.string());
      saved[-1] = (dir / "minimized.json").string();
    }
  }
  const std::string doc = fuzz_json(source, base, report, saved, reproduce);
  if (o->has("output") && !write_file(o->get("output"), doc + "\n")) return write_failed(o->get("output"));
  if (o->has("save-dir")) {
    const std::filesystem::path dir = o->get("save-dir");
    auto parsed = json::parse(doc);
    std::string err;
    write_file(dir / "fuzz.json", doc + "\n");
    if (parsed.value) write_file(dir / "report.md", markdown_report(*parsed.value, err).value_or(""));
  }
  const bool failed = report.failed > 0 || report.errors > 0;
  if (o->get("format") == "json") {
    std::cout << doc << "\n";
    return failed ? kExitFailed : kExitOk;
  }

  std::cout << source << ": " << (failed ? "FAIL" : "PASS") << "  " << fo.cases << " cases, reference '" << ref_name
            << "' vs candidate '" << cand_name << "', seed " << fo.seed << ", " << num(report.elapsed_ms) << " ms\n";
  std::cout << "  passed " << report.passed << ", failed " << report.failed << ", invalid " << report.invalid
            << ", errors " << report.errors << "\n";
  if (!report.invalid_codes.empty()) {
    std::cout << "  invalid configurations:";
    for (const auto& [code, n] : report.invalid_codes) std::cout << " " << code << " x" << n;
    std::cout << "\n";
  }
  for (std::size_t i = 0; i < report.failures.size() && i < 10; ++i) {
    const auto& c = report.failures[i];
    std::string codes;
    for (const auto& x : c.codes) codes += (codes.empty() ? "" : ",") + x;
    std::cout << "  case " << c.index << ": " << codes
              << (c.divergent_operation.empty() ? "" : " at '" + c.divergent_operation + "'") << "  [" << c.mutation
              << "]\n";
  }
  if (report.failures.size() > 10) std::cout << "  ... " << report.failures.size() - 10 << " more\n";
  if (report.minimized) {
    const auto& m = *report.minimized;
    std::cout << "  minimized case " << report.failures.front().index << " in " << m.evaluations << " evaluations to "
              << plural(m.workload.operations.size(), "operation") << ":\n";
    for (const auto& s : m.steps) std::cout << "    - " << s << "\n";
    std::cout << "    tensors: ";
    for (std::size_t i = 0; i < m.workload.tensors.size(); ++i) {
      std::cout << (i > 0 ? ", " : "") << m.workload.tensors[i].id << " " << format_shape(m.workload.tensors[i].shape);
    }
    std::cout << "\n";
  }
  if (!saved.empty()) std::cout << "  saved " << saved.size() << " manifest(s) to " << o->get("save-dir") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// benchmark

int cmd_benchmark(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "benchmark",
      [] {
        auto s = kBackendOptionNames;
        s.insert({"backend", "warmup", "iterations"});
        return s;
      }(),
      {}, true, error);
  if (!o) return usage_error(error);
  BenchmarkOptions bo;
  const auto warmup = parse_int(*o, "warmup", 10, 0, error);
  const auto iterations = parse_int(*o, "iterations", 100, 1, error);
  if (!error.empty()) return usage_error(error);
  bo.warmup = static_cast<int>(*warmup);
  bo.iterations = static_cast<int>(*iterations);

  const std::string& source = *o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  if (!manifest.ok()) {
    print_diagnostics(source, manifest.diagnostics);
    std::cout << source << ": not benchmarked (invalid manifest)\n";
    return kExitFailed;
  }
  BackendFactoryContext ctx(*o);
  const std::string name = single_backend_name(*o, "cpu");
  auto backend = ctx.create(name, options_for(name, ctx));
  if (!backend || ctx.diagnostics.has_errors()) {
    print_diagnostics(source, ctx.diagnostics.items());
    return kExitFailed;
  }
  const std::string reproduce = "aixray benchmark " + source + " --backend=" + name + backend_flags(*o) +
                                " --warmup=" + std::to_string(bo.warmup) +
                                " --iterations=" + std::to_string(bo.iterations);
  const BenchmarkResult r = run_benchmark(*manifest.workload, *backend, bo);
  const std::string doc = benchmark_json(source, *manifest.workload, r, reproduce);
  if (o->has("output") && !write_file(o->get("output"), doc + "\n")) return write_failed(o->get("output"));
  const bool failed = !r.ok || (o->flag("strict") && count(r.diagnostics, Severity::Warning) > 0);
  if (o->get("format") == "json") {
    std::cout << doc << "\n";
    return failed ? kExitFailed : kExitOk;
  }
  print_diagnostics(source, r.diagnostics);
  if (!r.ok) {
    std::cout << source << ": benchmark failed\n";
    return kExitFailed;
  }
  std::cout << source << ": benchmarked on '" << name << "' (" << bo.warmup << " warm-up, " << bo.iterations
            << " measured)\n";
  std::cout << "  " << pad("metric (ms)", 12) << pad("median", 11) << pad("mean", 11) << pad("min", 11)
            << pad("max", 11) << pad("p10", 11) << pad("p90", 11) << pad("MAD", 11) << "CV\n";
  for (const auto& [label, s] : {std::pair{"execution", r.execution}, std::pair{"end-to-end", r.end_to_end}}) {
    std::cout << "  " << pad(label, 12) << pad(num(s.median), 11) << pad(num(s.mean), 11) << pad(num(s.min), 11)
              << pad(num(s.max), 11) << pad(num(s.p10), 11) << pad(num(s.p90), 11) << pad(num(s.mad), 11) << num(s.cv)
              << "\n";
  }
  std::cout << "  cold start: " << num(r.cold_start_ms) << " ms   tensor storage: " << r.tensor_bytes
            << " bytes   peak RSS: " << r.peak_rss_kib << " KiB   compilation: n/a\n";
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// regression

int cmd_regression(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "regression", {"baseline", "current", "threshold", "noise-factor"}, {}, false, error);
  if (!o) return usage_error(error);
  if (o->file) return usage_error("regression takes --baseline and --current, not a positional file");
  if (o->multi["baseline"].empty() || o->multi["current"].empty()) {
    return usage_error("regression requires --baseline=FILE and --current=FILE (each repeatable)");
  }
  RegressionOptions ro;
  const auto threshold = parse_double(*o, "threshold", error);
  const auto noise = parse_double(*o, "noise-factor", error);
  if (!error.empty()) return usage_error(error);
  if (threshold) ro.threshold_percent = *threshold;
  if (noise) ro.noise_factor = *noise;

  const auto& baseline = o->multi["baseline"];
  const auto& current = o->multi["current"];
  const RegressionResult r =
      compare_benchmark_files({baseline.begin(), baseline.end()}, {current.begin(), current.end()}, ro);
  const std::string doc = regression_json(baseline, current, ro, r);
  if (o->has("output") && !write_file(o->get("output"), doc + "\n")) return write_failed(o->get("output"));
  const bool failed = r.status == RegressionResult::Status::Regression ||
                      r.status == RegressionResult::Status::NotComparable ||
                      (o->flag("strict") && r.status == RegressionResult::Status::PossibleRegression);
  if (o->get("format") == "json") {
    std::cout << doc << "\n";
    return failed ? kExitFailed : kExitOk;
  }
  print_diagnostics(current.front(), r.diagnostics);
  if (r.status == RegressionResult::Status::NotComparable) {
    std::cout << "Status: NOT COMPARABLE\n";
    return kExitFailed;
  }
  std::string status(to_string(r.status));
  for (char& c : status) c = c == '-' ? ' ' : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  std::cout << "Workload: " << r.workload << "\n";
  std::cout << "Baseline Median: " << num(r.baseline_median_ms) << " ms  ("
            << plural(static_cast<std::size_t>(r.baseline_runs), "run") << ")\n";
  std::cout << "Current Median:  " << num(r.current_median_ms) << " ms  ("
            << plural(static_cast<std::size_t>(r.current_runs), "run") << ")\n\n";
  std::cout << "Change: " << (r.change_percent >= 0 ? "+" : "") << num(r.change_percent) << "%   (threshold "
            << num(ro.threshold_percent) << "%, noise bound " << num(r.noise_ms) << " ms, "
            << (r.significant ? "beyond noise" : "within noise") << ")\n";
  std::cout << "Noise estimate: " << r.method << "\n\n";
  std::cout << "Status: " << status << "\n";
  if (!r.condition_differences.empty()) {
    std::cout << "\nConditions differ:\n";
    for (const auto& d : r.condition_differences) std::cout << "- " << d << "\n";
  }
  if (!r.recommendations.empty()) {
    std::cout << "\nFurther investigation recommended:\n";
    for (const auto& x : r.recommendations) std::cout << "- " << x << "\n";
  }
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// report

int cmd_report(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "report", {}, {}, true, error);
  if (!o) return usage_error(error);
  const std::string format = o->get("format", "markdown");
  std::ifstream in(*o->file, std::ios::binary);
  if (!in) {
    std::cerr << "aixray: cannot read '" << *o->file << "'\n";
    return kExitFailed;
  }
  std::stringstream buffer;
  buffer << in.rdbuf();
  auto parsed = json::parse(buffer.str());
  if (!parsed.value) {
    std::cerr << "aixray: '" << *o->file << "' is not valid JSON: " << parsed.error->message << "\n";
    return kExitFailed;
  }
  std::string text;
  if (format == "json") {
    text = buffer.str();
  } else {
    auto md = markdown_report(*parsed.value, error);
    if (!md) {
      std::cerr << "aixray: " << *o->file << ": " << error << "\n";
      return kExitFailed;
    }
    text = *md;
  }
  if (o->has("output")) {
    if (!write_file(o->get("output"), text)) return write_failed(o->get("output"));
    std::cout << "wrote " << o->get("output") << "\n";
  } else {
    std::cout << text;
  }
  return kExitOk;
}

// ---------------------------------------------------------------------------
// backends

int cmd_backends(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "backends", {}, {}, false, error);
  if (!o) return usage_error(error);
  BackendFactoryContext ctx(*o);
  std::string json_out = "{\"format\":\"aixray.backends.v1\",\"backends\":[";
  bool first = true;
  for (const auto& name : ctx.registry().names()) {
    auto backend = ctx.create(name, {});
    if (!backend) continue;
    const BackendCapabilities& c = backend->capabilities();
    if (o->get("format") == "json") {
      std::string ops;
      for (const auto& [op, dtypes] : c.operations) {
        std::vector<std::string> d;
        for (const DType x : dtypes) d.emplace_back(to_string(x));
        ops += (ops.empty() ? "" : ",") + json::quote(to_string(op)) + ":" + list_json(d);
      }
      json_out += std::string(first ? "" : ",") + "{\"name\":" + json::quote(c.name) +
                  ",\"kind\":" + json::quote(c.kind) + ",\"description\":" + json::quote(c.description) +
                  ",\"operations\":{" + ops + "}" + ",\"strided_tensors\":" + (c.strided_tensors ? "true" : "false") +
                  ",\"max_rank\":" + std::to_string(c.max_rank) +
                  ",\"max_tensor_bytes\":" + std::to_string(c.max_tensor_bytes) +
                  ",\"max_total_bytes\":" + std::to_string(c.max_total_bytes) +
                  ",\"deterministic\":" + (c.deterministic ? "true" : "false") + "}";
      first = false;
      continue;
    }
    std::cout << c.name << " (" << c.kind << ")\n  " << c.description << "\n";
    for (const auto& [op, dtypes] : c.operations) {
      std::string list;
      for (const DType d : dtypes) list += (list.empty() ? "" : ", ") + std::string(to_string(d));
      std::cout << "  " << pad(std::string(to_string(op)), 10) << list << "\n";
    }
    std::cout << "  layouts:   " << (c.strided_tensors ? "contiguous and strided" : "contiguous only") << "\n";
    std::cout << "  max rank:  " << c.max_rank << "\n";
    std::cout << "  limits:    " << (c.max_tensor_bytes >> 20) << " MiB per tensor, " << (c.max_total_bytes >> 20)
              << " MiB total\n";
    std::cout << "  deterministic: " << (c.deterministic ? "yes" : "no") << "\n\n";
  }
  if (o->get("format") == "json")
    std::cout << json_out << "],\"diagnostics\":" << diagnostics_json(ctx.diagnostics.items()) << "}\n";
  else
    print_diagnostics("backends", ctx.diagnostics.items());
  return ctx.diagnostics.has_errors() ? kExitFailed : kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string_view> args;
  for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  if (args.empty()) {
    print_usage(std::cerr);
    return kExitUsage;
  }
  const std::string_view command = args.front();
  const std::vector<std::string_view> rest(args.begin() + 1, args.end());

  if (command == "help" || command == "--help" || command == "-h") {
    print_usage(std::cout);
    return kExitOk;
  }
  if (command == "version" || command == "--version") {
    std::cout << "aixray " << AIXRAY_VERSION << "\n";
    return kExitOk;
  }
  if (command == "validate") return cmd_validate(rest);
  if (command == "run") return cmd_run(rest);
  if (command == "compare") return cmd_compare(rest);
  if (command == "fuzz") return cmd_fuzz(rest);
  if (command == "benchmark") return cmd_benchmark(rest);
  if (command == "regression") return cmd_regression(rest);
  if (command == "report") return cmd_report(rest);
  if (command == "backends") return cmd_backends(rest);
  return usage_error("unknown command '" + std::string(command) + "'");
}
