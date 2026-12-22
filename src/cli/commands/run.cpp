// aixray run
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
  const std::string& source = o->file;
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
      line += "  min " + pad(format_general(s.min), 12) + " max " + pad(format_general(s.max), 12) + " mean " +
              pad(format_general(s.mean), 12);
      if (s.nan_count + s.inf_count > 0)
        line += "  nan " + std::to_string(s.nan_count) + "  inf " + std::to_string(s.inf_count);
      std::cout << line << " checksum " << s.checksum << "\n";
    }
  }
  std::cout << "  timing:    inputs " << format_general(result.input_generation_ms) << " ms, execution "
            << format_general(result.execution_ms) << " ms (single run; use `aixray benchmark` to measure)\n";
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: aixray run " << source << " --backend=" << caps.name << backend_flags(*o) << "\n";
  return failed ? kExitFailed : kExitOk;
}

}  // namespace aixray::cli
