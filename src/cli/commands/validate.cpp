// aixray validate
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

#include "../cli.hpp"
#include "aixray/backend.hpp"
#include "aixray/benchmark.hpp"
#include "aixray/comparison.hpp"
#include "aixray/execution.hpp"
#include "aixray/fuzzing.hpp"
#include "aixray/manifest.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/report.hpp"
#include "aixray/run_report.hpp"
#include "aixray/text.hpp"

namespace aixray::cli {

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
  const std::string& source = o->file;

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
             ",\"operation_count\":" + std::to_string(w.operations.size()) +
             ",\"inputs\":" + json::string_array(w.inputs) + ",\"outputs\":" + json::string_array(w.outputs) +
             std::string(",\"outputs_inferred\":") + (w.outputs_declared ? "false" : "true") +
             ",\"execution_order\":" + json::string_array(order) +
             ",\"atol\":" + json::format_number(w.tolerance.atol) +
             ",\"rtol\":" + json::format_number(w.tolerance.rtol) + "}";
    } else {
      out += ",\"workload\":null";
    }
    std::cout << out << "}\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, diags);
  if (failed || !result.workload) {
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

}  // namespace aixray::cli
