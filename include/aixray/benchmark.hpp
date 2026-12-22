// Benchmark harness and performance regression analysis.
//
// What is measured, per workload and backend:
//   cold start    allocation + input generation + the first execution, once
//   execution     Backend::execute() only, after `warmup` unmeasured runs,
//                 repeated `iterations` times
//   end to end    allocation + input generation + execution, repeated
//   memory        bytes of tensor storage, and the process's peak RSS
// Compilation time is reported as null: no current backend compiles.
//
// Regression analysis compares medians. Timing varies not only between the
// iterations of one run but between runs (separate processes see different
// CPU frequency, cache and scheduling state), and one run per side cannot
// measure that second kind of noise. So:
//   - with fewer than 3 benchmark files per side, a change above the threshold
//     is at most a POSSIBLE regression;
//   - with 3 or more independent files per side, the medians of the runs give
//     a between-run standard error; a change above the threshold AND beyond
//     `noise_factor` standard errors is a REGRESSION.
// The within-run noise (from the median absolute deviation) is always a lower
// bound on the noise.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/diagnostics.hpp"
#include "aixray/workload.hpp"

namespace aixray {

struct SampleStats {
  std::size_t count = 0;
  double min = 0, max = 0, mean = 0, median = 0, stddev = 0;
  double mad = 0;  // median absolute deviation
  double p10 = 0, p90 = 0;
  double cv = 0;  // stddev / mean
};

SampleStats summarize(std::vector<double> samples);

struct BenchmarkOptions {
  int warmup = 10;
  int iterations = 100;
};

struct BenchmarkResult {
  std::vector<Diagnostic> diagnostics;
  bool ok = false;
  std::string backend;
  BenchmarkOptions options;
  double cold_start_ms = 0;
  std::vector<double> execution_ms;
  std::vector<double> end_to_end_ms;
  SampleStats execution;
  SampleStats end_to_end;
  std::int64_t tensor_bytes = 0;
  std::int64_t peak_rss_kib = 0;
};

BenchmarkResult run_benchmark(const Workload& workload, Backend& backend, const BenchmarkOptions& options);

// "aixray.benchmark.v1" document.
std::string benchmark_json(const std::string& manifest_path, const Workload& workload, const BenchmarkResult& result,
                           const std::string& reproduce);

struct RegressionOptions {
  double threshold_percent = 5.0;  // relative change of the median that matters
  double noise_factor = 3.0;       // multiples of the combined standard error
  int min_runs = 3;                // independent files per side needed for a definitive verdict
};

struct RegressionResult {
  enum class Status { NoChange, Improvement, PossibleRegression, Regression, NotComparable };
  Status status = Status::NotComparable;
  std::string workload;
  std::string metric = "execution";
  double baseline_median_ms = 0;
  double current_median_ms = 0;
  double change_percent = 0;
  double noise_ms = 0;       // the noise bound the difference was compared with
  bool significant = false;  // |difference| > noise bound
  int baseline_runs = 0;
  int current_runs = 0;
  std::string method;                              // how the noise bound was estimated
  std::vector<std::string> condition_differences;  // facts: what differs between the two measurements
  std::vector<std::string> recommendations;        // what to check next (not conclusions)
  std::vector<Diagnostic> diagnostics;
};

std::string_view to_string(RegressionResult::Status status);

// Each side is one or more "aixray.benchmark.v1" files of the same workload,
// ideally from separate processes.
RegressionResult compare_benchmark_files(const std::vector<std::filesystem::path>& baseline,
                                         const std::vector<std::filesystem::path>& current,
                                         const RegressionOptions& options);

// "aixray.regression.v1" document.
std::string regression_json(const std::vector<std::string>& baseline, const std::vector<std::string>& current,
                            const RegressionOptions& options, const RegressionResult& result);

}  // namespace aixray
