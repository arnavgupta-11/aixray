// aixray command-line interface.
//
// Exit codes:
//   0  success (for `validate`: no errors; with --strict, also no warnings)
//   1  the manifest has error diagnostics (or warnings with --strict)
//   2  command-line usage error

#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/manifest.hpp"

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
         "  validate <manifest.json> [--format=text|json] [--strict]\n"
         "      Check a workload manifest against schema 1.0 and report diagnostics.\n"
         "      --strict treats warnings as failures.\n"
         "  version     Print the AIXRay version.\n"
         "  help        Show this message.\n"
         "\n"
         "Planned (not implemented yet): run, compare, fuzz, benchmark, regression, report.\n";
}

int usage_error(const std::string& message) {
  std::cerr << "aixray: " << message << "\n\n";
  print_usage(std::cerr);
  return kExitUsage;
}

std::string op_signature(const Operation& op) {
  std::string s = std::string(to_string(op.type)) + "(";
  for (std::size_t i = 0; i < op.inputs.size(); ++i) {
    if (i > 0) s += ", ";
    s += op.inputs[i];
  }
  if (op.type == OpType::Softmax || op.type == OpType::LayerNorm) {
    s += "; axis=" + std::to_string(op.attributes.axis);
    if (op.type == OpType::LayerNorm) s += ", epsilon=" + json::format_number(op.attributes.epsilon);
  }
  s += ") -> ";
  for (std::size_t i = 0; i < op.outputs.size(); ++i) {
    if (i > 0) s += ", ";
    s += op.outputs[i];
  }
  return s;
}

std::string tensor_summary(const Workload& w, const std::vector<std::string>& ids) {
  std::string s;
  for (const auto& id : ids) {
    if (!s.empty()) s += ", ";
    const TensorDescriptor* t = w.find_tensor(id);
    s += id;
    if (t != nullptr) {
      s += " " + format_shape(t->shape) + " " + std::string(to_string(t->dtype));
      if (t->layout == Layout::Strided) s += " strides=" + format_shape(t->strides);
    }
  }
  return s.empty() ? "(none)" : s;
}

std::string json_string_list(const std::vector<std::string>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ",";
    out += json::quote(values[i]);
  }
  return out + "]";
}

std::string plural(std::size_t n, std::string_view word) {
  return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s");
}

void print_text(const std::string& source, const ManifestResult& result, bool failed) {
  for (const auto& d : result.diagnostics) std::cout << format_text(d, source);

  std::size_t errors = 0;
  std::size_t warnings = 0;
  for (const auto& d : result.diagnostics) {
    errors += d.severity == Severity::Error ? 1 : 0;
    warnings += d.severity == Severity::Warning ? 1 : 0;
  }

  if (!result.diagnostics.empty()) std::cout << "\n";
  if (failed || !result.workload) {
    std::cout << source << ": invalid (" << plural(errors, "error") << ", " << plural(warnings, "warning") << ")\n";
    return;
  }

  const Workload& w = *result.workload;
  std::cout << source << ": valid (" << plural(w.operations.size(), "operation") << ", "
            << plural(w.tensors.size(), "tensor") << ", " << plural(warnings, "warning") << ")\n";
  std::cout << "  workload: " << w.name << " (schema " << w.schema_version << ", seed " << w.seed << ")\n";
  std::cout << "  inputs:   " << tensor_summary(w, w.inputs) << "\n";
  std::cout << "  outputs:  " << tensor_summary(w, w.outputs) << (w.outputs_declared ? "" : "  (inferred)") << "\n";
  for (std::size_t k = 0; k < w.execution_order.size(); ++k) {
    const Operation& op = w.operations[w.execution_order[k]];
    std::cout << (k == 0 ? "  order:    " : "            ") << k + 1 << ". " << op.id << ": "
              << op_signature(op) << "\n";
  }
  std::cout << "  checks:   atol=" << json::format_number(w.tolerance.atol)
            << " rtol=" << json::format_number(w.tolerance.rtol) << "\n";
  std::cout << "  note:     operation shape/dtype contracts are not checked yet (Milestone 2)\n";
}

void print_json(const std::string& source, const ManifestResult& result, bool failed) {
  std::string out = "{";
  out += "\"tool\":\"aixray\",\"version\":" + json::quote(AIXRAY_VERSION);
  out += ",\"command\":\"validate\",\"file\":" + json::quote(source);
  out += std::string(",\"valid\":") + (failed ? "false" : "true");
  out += ",\"diagnostics\":[";
  for (std::size_t i = 0; i < result.diagnostics.size(); ++i) {
    if (i > 0) out += ",";
    out += to_json(result.diagnostics[i]);
  }
  out += "]";
  if (result.workload) {
    const Workload& w = *result.workload;
    std::vector<std::string> order;
    for (const std::size_t i : w.execution_order) order.push_back(w.operations[i].id);
    out += ",\"workload\":{";
    out += "\"name\":" + json::quote(w.name);
    out += ",\"schema_version\":" + json::quote(w.schema_version);
    out += ",\"seed\":" + std::to_string(w.seed);
    out += ",\"tensor_count\":" + std::to_string(w.tensors.size());
    out += ",\"operation_count\":" + std::to_string(w.operations.size());
    out += ",\"inputs\":" + json_string_list(w.inputs);
    out += ",\"outputs\":" + json_string_list(w.outputs);
    out += std::string(",\"outputs_inferred\":") + (w.outputs_declared ? "false" : "true");
    out += ",\"execution_order\":" + json_string_list(order);
    out += ",\"atol\":" + json::format_number(w.tolerance.atol);
    out += ",\"rtol\":" + json::format_number(w.tolerance.rtol);
    out += "}";
  } else {
    out += ",\"workload\":null";
  }
  out += "}";
  std::cout << out << "\n";
}

int cmd_validate(const std::vector<std::string_view>& args) {
  std::optional<std::string> file;
  std::string format = "text";
  bool strict = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--strict") {
      strict = true;
    } else if (arg.starts_with("--format=")) {
      format = std::string(arg.substr(9));
    } else if (arg == "--format") {
      if (i + 1 >= args.size()) return usage_error("--format requires a value (text or json)");
      format = std::string(args[++i]);
    } else if (arg.starts_with("-") && arg != "-") {
      return usage_error("unknown option '" + std::string(arg) + "' for validate");
    } else if (file) {
      return usage_error("validate takes exactly one manifest file");
    } else {
      file = std::string(arg);
    }
  }
  if (!file) return usage_error("validate requires a manifest file");
  if (format != "text" && format != "json") return usage_error("--format must be 'text' or 'json', got '" + format + "'");

  const ManifestResult result = load_manifest(std::filesystem::path(*file));
  bool failed = !result.ok();
  if (strict) {
    for (const auto& d : result.diagnostics) failed = failed || d.severity == Severity::Warning;
  }

  if (format == "json") {
    print_json(*file, result, failed);
  } else {
    print_text(*file, result, failed);
  }
  return failed ? kExitFailed : kExitOk;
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

  return usage_error("unknown command '" + std::string(command) + "'");
}
