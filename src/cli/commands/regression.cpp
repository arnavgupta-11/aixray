// aixray regression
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

int cmd_regression(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "regression", {"baseline", "current", "threshold", "noise-factor"}, {}, false, error);
  if (!o) return usage_error(error);
  if (o->has_file) return usage_error("regression takes --baseline and --current, not a positional file");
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
  std::cout << "Baseline Median: " << format_general(r.baseline_median_ms) << " ms  ("
            << plural(static_cast<std::size_t>(r.baseline_runs), "run") << ")\n";
  std::cout << "Current Median:  " << format_general(r.current_median_ms) << " ms  ("
            << plural(static_cast<std::size_t>(r.current_runs), "run") << ")\n\n";
  std::cout << "Change: " << (r.change_percent >= 0 ? "+" : "") << format_general(r.change_percent) << "%   (threshold "
            << format_general(ro.threshold_percent) << "%, noise bound " << format_general(r.noise_ms) << " ms, "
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

}  // namespace aixray::cli
