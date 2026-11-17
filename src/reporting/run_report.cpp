#include "aixray/run_report.hpp"

#include <cmath>

#include "aixray/environment.hpp"
#include "aixray/json.hpp"

namespace aixray {

std::string json_value(double value) {
  if (std::isnan(value)) return "\"NaN\"";
  if (std::isinf(value)) return value > 0 ? "\"Infinity\"" : "\"-Infinity\"";
  return json::format_number(value);
}

namespace {

std::string int_list(const std::vector<std::int64_t>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(values[i]);
  }
  return out + "]";
}

std::string init_json(const InitSpec& spec) {
  std::string out = "{\"distribution\":" + json::quote(to_string(spec.kind));
  switch (spec.kind) {
    case InitKind::Uniform:
      out += ",\"low\":" + json_value(spec.low) + ",\"high\":" + json_value(spec.high);
      break;
    case InitKind::Normal:
      out += ",\"mean\":" + json_value(spec.mean) + ",\"std\":" + json_value(spec.stddev);
      break;
    case InitKind::Constant:
      out += ",\"value\":" + json_value(spec.value);
      break;
  }
  return out + "}";
}

std::string stats_json(const TensorStats& s) {
  std::string out = "{";
  out += "\"count\":" + std::to_string(s.count);
  out += ",\"nan\":" + std::to_string(s.nan_count);
  out += ",\"inf\":" + std::to_string(s.inf_count);
  out += ",\"min\":" + json_value(s.min);
  out += ",\"max\":" + json_value(s.max);
  out += ",\"mean\":" + json_value(s.mean);
  out += ",\"checksum\":" + json::quote(s.checksum);
  return out + "}";
}

}  // namespace

std::string run_report_json(const std::string& manifest_path, const Workload* w, const RunResult& result,
                            const RunReportOptions& options) {
  std::string out = "{";
  out += "\"format\":" + json::quote(kRunFormat);
  out += ",\"manifest\":" + json::quote(manifest_path);
  out += std::string(",\"status\":") + (result.ok() ? "\"ok\"" : "\"failed\"");

  if (w != nullptr) {
    out += ",\"workload\":{\"name\":" + json::quote(w->name) + ",\"schema_version\":" + json::quote(w->schema_version) +
           ",\"seed\":" + std::to_string(w->seed) + ",\"atol\":" + json_value(w->tolerance.atol) +
           ",\"rtol\":" + json_value(w->tolerance.rtol) + "}";
  } else {
    out += ",\"workload\":null";
  }
  out += ",\"backend\":" + (result.backend.empty() ? std::string("null") : json::quote(result.backend));
  if (options.include_environment) out += ",\"environment\":" + to_json(collect_environment());

  out += ",\"timing_ms\":{\"input_generation\":" + json_value(result.input_generation_ms) +
         ",\"execution\":" + json_value(result.execution_ms) + ",\"runs\":1}";

  out += ",\"diagnostics\":[";
  for (std::size_t i = 0; i < result.diagnostics.size(); ++i) {
    if (i > 0) out += ",";
    out += to_json(result.diagnostics[i]);
  }
  out += "]";

  out += ",\"tensors\":[";
  if (w != nullptr && result.executed) {
    for (std::size_t i = 0; i < w->tensors.size(); ++i) {
      const TensorDescriptor& t = w->tensors[i];
      const TensorRole role = role_of(*w, i);
      if (i > 0) out += ",";
      out += "{\"id\":" + json::quote(t.id);
      out += ",\"role\":" + json::quote(to_string(role));
      out += ",\"dtype\":" + json::quote(to_string(t.dtype));
      out += ",\"shape\":" + int_list(t.shape);
      out += ",\"layout\":" + json::quote(to_string(t.layout));
      out += ",\"strides\":" + int_list(t.strides);
      if (role == TensorRole::Input) out += ",\"init\":" + init_json(t.init);
      out += ",\"stats\":" + stats_json(compute_stats(result.tensors[i]));
      if (options.include_values) {
        out += ",\"values\":[";
        const auto values = result.tensors[i].logical_values();
        for (std::size_t k = 0; k < values.size(); ++k) {
          if (k > 0) out += ",";
          out += json_value(values[k]);
        }
        out += "]";
      }
      out += "}";
    }
  }
  out += "]}";
  return out;
}

}  // namespace aixray
