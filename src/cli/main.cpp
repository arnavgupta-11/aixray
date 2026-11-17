// aixray command-line interface.
//
// Exit codes:
//   0  success
//   1  the workload has error diagnostics (or warnings with --strict), or
//      execution failed
//   2  command-line usage error, or an output file could not be written

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/execution.hpp"
#include "aixray/manifest.hpp"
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
  out << "usage: aixray <command> [options]\n"
         "\n"
         "commands:\n"
         "  validate <manifest.json> [--backend=NAME] [--format=text|json] [--strict]\n"
         "      Check a manifest: schema, graph structure and operation contracts.\n"
         "      With --backend, also check that the backend can run it.\n"
         "  run <manifest.json> [--backend=cpu] [--format=text|json] [--output=FILE] [--values] [--strict]\n"
         "      Generate inputs from the manifest seed, execute, and summarize every tensor.\n"
         "      --output writes the full result, including all tensor values, as JSON.\n"
         "      --values includes tensor values in JSON printed to stdout.\n"
         "  backends    List available backends and their capabilities.\n"
         "  version     Print the AIXRay version.\n"
         "  help        Show this message.\n"
         "\n"
         "--strict makes warnings fail the command.\n"
         "Planned: compare, fuzz, benchmark, regression, report.\n";
}

int usage_error(const std::string& message) {
  std::cerr << "aixray: " << message << "\n\n";
  print_usage(std::cerr);
  return kExitUsage;
}

// ---------------------------------------------------------------------------
// Option parsing

struct Options {
  std::optional<std::string> file;
  std::string format = "text";
  std::optional<std::string> backend;
  std::optional<std::string> output;
  bool strict = false;
  bool values = false;
};

// Accepts "--name=value" and "--name value".
bool take_value(const std::vector<std::string_view>& args, std::size_t& i, std::string_view name,
                std::optional<std::string>& out, std::string& error) {
  const std::string_view arg = args[i];
  const std::string prefix = std::string(name) + "=";
  if (arg.starts_with(prefix)) {
    out = std::string(arg.substr(prefix.size()));
    return true;
  }
  if (arg == name) {
    if (i + 1 >= args.size()) {
      error = std::string(name) + " requires a value";
      return true;
    }
    out = std::string(args[++i]);
    return true;
  }
  return false;
}

std::optional<Options> parse_options(const std::vector<std::string_view>& args, std::string_view command,
                                     bool allow_run_options, std::string& error) {
  Options o;
  for (std::size_t i = 0; i < args.size() && error.empty(); ++i) {
    const std::string_view arg = args[i];
    std::optional<std::string> format;
    if (arg == "--strict") {
      o.strict = true;
    } else if (take_value(args, i, "--format", format, error)) {
      if (format) o.format = *format;
    } else if (take_value(args, i, "--backend", o.backend, error)) {
    } else if (allow_run_options && take_value(args, i, "--output", o.output, error)) {
    } else if (allow_run_options && arg == "--values") {
      o.values = true;
    } else if (arg.starts_with("-") && arg != "-") {
      error = "unknown option '" + std::string(arg) + "' for " + std::string(command);
    } else if (o.file) {
      error = std::string(command) + " takes exactly one manifest file";
    } else {
      o.file = std::string(arg);
    }
  }
  if (!error.empty()) return std::nullopt;
  if (!o.file) {
    error = std::string(command) + " requires a manifest file";
    return std::nullopt;
  }
  if (o.format != "text" && o.format != "json") {
    error = "--format must be 'text' or 'json', got '" + o.format + "'";
    return std::nullopt;
  }
  return o;
}

// ---------------------------------------------------------------------------
// Shared formatting

std::string plural(std::size_t n, std::string_view word) {
  return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s");
}

std::size_t count(const std::vector<Diagnostic>& diagnostics, Severity severity) {
  std::size_t n = 0;
  for (const auto& d : diagnostics) n += d.severity == severity ? 1 : 0;
  return n;
}

bool has_warnings(const std::vector<Diagnostic>& diagnostics) { return count(diagnostics, Severity::Warning) > 0; }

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

std::string tensor_brief(const TensorDescriptor& t) {
  std::string s = t.id + " " + format_shape(t.shape) + " " + std::string(to_string(t.dtype));
  if (t.layout == Layout::Strided) s += " strides=" + format_shape(t.strides);
  return s;
}

std::string tensor_list(const Workload& w, const std::vector<std::string>& ids) {
  std::string s;
  for (const auto& id : ids) {
    if (!s.empty()) s += ", ";
    s += tensor_brief(*w.find_tensor(id));
  }
  return s.empty() ? "(none)" : s;
}

std::string init_brief(const InitSpec& spec) {
  switch (spec.kind) {
    case InitKind::Uniform:
      return "uniform(" + json::format_number(spec.low) + ", " + json::format_number(spec.high) + ")";
    case InitKind::Normal:
      return "normal(" + json::format_number(spec.mean) + ", " + json::format_number(spec.stddev) + ")";
    case InitKind::Constant:
      return "constant(" + json::format_number(spec.value) + ")";
  }
  return "?";
}

std::string number(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.6g", v);
  return buf;
}

void print_diagnostics(const std::string& source, const std::vector<Diagnostic>& diagnostics) {
  for (const auto& d : diagnostics) std::cout << format_text(d, source);
  if (!diagnostics.empty()) std::cout << "\n";
}

std::string diagnostics_json(const std::vector<Diagnostic>& diagnostics) {
  std::string out = "[";
  for (std::size_t i = 0; i < diagnostics.size(); ++i) out += (i > 0 ? "," : "") + to_json(diagnostics[i]);
  return out + "]";
}

std::string string_list_json(const std::vector<std::string>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) out += (i > 0 ? "," : "") + json::quote(values[i]);
  return out + "]";
}

// Creates the backend named in the options, or reports AXR-401.
std::unique_ptr<Backend> make_backend(const std::string& name, std::vector<Diagnostic>& diagnostics) {
  const BackendRegistry registry = BackendRegistry::with_builtin_backends();
  auto backend = registry.create(name);
  if (!backend) {
    Diagnostics d;
    auto& diag = d.report(codes::kUnknownBackend, "No backend named '" + name + "' is available in this build");
    diag.expected = registry.names();
    diag.received = {name};
    diag.hint = "run `aixray backends` to list them";
    diagnostics = d.items();
  }
  return backend;
}

// ---------------------------------------------------------------------------
// validate

int cmd_validate(const std::vector<std::string_view>& args) {
  std::string error;
  const auto options = parse_options(args, "validate", false, error);
  if (!options) return usage_error(error);
  const std::string& source = *options->file;

  ValidationResult result;
  std::unique_ptr<Backend> backend;
  if (options->backend) backend = make_backend(*options->backend, result.diagnostics);
  if (!options->backend || backend) {
    result = validate_workload_file(source, backend ? &backend->capabilities() : nullptr);
  }
  const bool failed = !result.ok() || (options->strict && has_warnings(result.diagnostics));

  if (options->format == "json") {
    std::string out = "{\"tool\":\"aixray\",\"version\":" + json::quote(AIXRAY_VERSION);
    out += ",\"command\":\"validate\",\"file\":" + json::quote(source);
    out += ",\"backend\":" + (options->backend ? json::quote(*options->backend) : std::string("null"));
    out += std::string(",\"valid\":") + (failed ? "false" : "true");
    out += ",\"diagnostics\":" + diagnostics_json(result.diagnostics);
    if (result.workload) {
      const Workload& w = *result.workload;
      std::vector<std::string> order;
      for (const std::size_t i : w.execution_order) order.push_back(w.operations[i].id);
      out += ",\"workload\":{\"name\":" + json::quote(w.name);
      out += ",\"schema_version\":" + json::quote(w.schema_version);
      out += ",\"seed\":" + std::to_string(w.seed);
      out += ",\"tensor_count\":" + std::to_string(w.tensors.size());
      out += ",\"operation_count\":" + std::to_string(w.operations.size());
      out += ",\"inputs\":" + string_list_json(w.inputs);
      out += ",\"outputs\":" + string_list_json(w.outputs);
      out += std::string(",\"outputs_inferred\":") + (w.outputs_declared ? "false" : "true");
      out += ",\"execution_order\":" + string_list_json(order);
      out += ",\"atol\":" + json::format_number(w.tolerance.atol);
      out += ",\"rtol\":" + json::format_number(w.tolerance.rtol) + "}";
    } else {
      out += ",\"workload\":null";
    }
    std::cout << out << "}\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, result.diagnostics);
  const std::size_t errors = count(result.diagnostics, Severity::Error);
  const std::size_t warnings = count(result.diagnostics, Severity::Warning);
  if (failed) {
    std::cout << source << ": invalid (" << plural(errors, "error") << ", " << plural(warnings, "warning") << ")\n";
    return kExitFailed;
  }
  const Workload& w = *result.workload;
  std::cout << source << ": valid (" << plural(w.operations.size(), "operation") << ", "
            << plural(w.tensors.size(), "tensor") << ", " << plural(warnings, "warning") << ")\n";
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
  const auto options = parse_options(args, "run", true, error);
  if (!options) return usage_error(error);
  const std::string& source = *options->file;
  const std::string backend_name = options->backend.value_or("cpu");

  RunResult result;
  std::optional<Workload> workload;
  auto backend = make_backend(backend_name, result.diagnostics);
  if (backend) {
    ManifestResult parsed = load_manifest(source);
    if (parsed.workload) {
      workload = std::move(parsed.workload);
      result = run_workload(*workload, *backend);
      Diagnostics merged;
      merged.append(parsed.diagnostics);  // manifest warnings come first
      merged.append(result.diagnostics);
      result.diagnostics = merged.items();
    } else {
      result.backend = backend_name;
      result.diagnostics = parsed.diagnostics;
    }
  }
  const bool failed = !result.ok() || (options->strict && has_warnings(result.diagnostics));
  const Workload* w = workload ? &*workload : nullptr;

  if (options->output) {
    std::ofstream file(*options->output, std::ios::binary | std::ios::trunc);
    file << run_report_json(source, w, result, {true, true}) << "\n";
    if (!file) {
      std::cerr << "aixray: cannot write '" << *options->output << "'\n";
      return kExitUsage;
    }
  }

  if (options->format == "json") {
    std::cout << run_report_json(source, w, result, {options->values, true}) << "\n";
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

  std::size_t width = 0;
  std::size_t type_width = 0;
  std::size_t init_width = 0;
  for (std::size_t i = 0; i < w->tensors.size(); ++i) {
    const auto& t = w->tensors[i];
    width = std::max(width, t.id.size());
    type_width = std::max(type_width, format_shape(t.shape).size() + 1 + to_string(t.dtype).size());
    if (role_of(*w, i) == TensorRole::Input) init_width = std::max(init_width, init_brief(t.init).size());
  }
  auto pad = [](std::string s, std::size_t n) { return s.size() < n ? s + std::string(n - s.size(), ' ') : s; };
  const TensorRole roles[] = {TensorRole::Input, TensorRole::Intermediate, TensorRole::Output};
  for (const TensorRole role : roles) {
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
      line += "  min " + pad(number(s.min), 12) + " max " + pad(number(s.max), 12) + " mean " + pad(number(s.mean), 12);
      if (s.nan_count + s.inf_count > 0) {
        line += "  nan " + std::to_string(s.nan_count) + "  inf " + std::to_string(s.inf_count);
      }
      line += " checksum " + s.checksum;
      std::cout << line << "\n";
    }
  }
  std::cout << "  timing:    inputs " << number(result.input_generation_ms) << " ms, execution "
            << number(result.execution_ms) << " ms (single run, not a benchmark)\n";
  if (options->output) std::cout << "  wrote:     " << *options->output << "\n";
  std::cout << "  reproduce: aixray run " << source << " --backend=" << caps.name << "\n";
  return failed ? kExitFailed : kExitOk;
}

// ---------------------------------------------------------------------------
// backends

int cmd_backends(const std::vector<std::string_view>& args) {
  if (!args.empty()) return usage_error("backends takes no arguments");
  const BackendRegistry registry = BackendRegistry::with_builtin_backends();
  for (const auto& name : registry.names()) {
    const auto backend = registry.create(name);
    const BackendCapabilities& c = backend->capabilities();
    std::cout << c.name << " (" << c.kind << ")\n";
    std::cout << "  " << c.description << "\n";
    for (const auto& [op, dtypes] : c.operations) {
      std::string list;
      for (const DType d : dtypes) list += (list.empty() ? "" : ", ") + std::string(to_string(d));
      std::cout << "  " << to_string(op) << std::string(10 - to_string(op).size(), ' ') << list << "\n";
    }
    std::cout << "  layouts:   " << (c.strided_tensors ? "contiguous and strided" : "contiguous only") << "\n";
    std::cout << "  max rank:  " << c.max_rank << "\n";
    std::cout << "  limits:    " << (c.max_tensor_bytes >> 20) << " MiB per tensor, " << (c.max_total_bytes >> 20)
              << " MiB total\n";
    std::cout << "  deterministic: " << (c.deterministic ? "yes" : "no") << "\n";
  }
  return kExitOk;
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
  if (command == "backends") return cmd_backends(rest);
  return usage_error("unknown command '" + std::string(command) + "'");
}
