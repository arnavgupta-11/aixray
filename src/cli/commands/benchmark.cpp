// aixray benchmark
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
  bo.warmup = static_cast<int>(warmup);
  bo.iterations = static_cast<int>(iterations);

  const std::string& source = o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  if (!manifest.ok() || !manifest.workload) {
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
    std::cout << "  " << pad(label, 12) << pad(format_general(s.median), 11) << pad(format_general(s.mean), 11)
              << pad(format_general(s.min), 11) << pad(format_general(s.max), 11) << pad(format_general(s.p10), 11)
              << pad(format_general(s.p90), 11) << pad(format_general(s.mad), 11) << format_general(s.cv) << "\n";
  }
  std::cout << "  cold start: " << format_general(r.cold_start_ms) << " ms   tensor storage: " << r.tensor_bytes
            << " bytes   peak RSS: " << r.peak_rss_kib << " KiB   compilation: n/a\n";
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

}  // namespace aixray::cli
