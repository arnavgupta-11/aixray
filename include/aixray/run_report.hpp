// Serialization of run results ("aixray.run.v1" JSON documents).
#pragma once

#include <string>

#include "aixray/execution.hpp"
#include "aixray/workload.hpp"

namespace aixray {

inline constexpr const char* kRunFormat = "aixray.run.v1";

struct RunReportOptions {
  bool include_values = false;  // per-tensor element values in row-major order
  bool include_environment = true;
};

// `workload` may be null when the manifest could not be parsed.
std::string run_report_json(const std::string& manifest_path, const Workload* workload, const RunResult& result,
                            const RunReportOptions& options);

// JSON number for a double; NaN and infinities become the strings
// "NaN", "Infinity" and "-Infinity" because JSON has no literal for them.
std::string json_value(double value);

}  // namespace aixray
