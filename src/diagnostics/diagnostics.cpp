#include "aixray/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace aixray {

std::string_view to_string(Severity severity) {
  switch (severity) {
    case Severity::Error: return "error";
    case Severity::Warning: return "warning";
    case Severity::Info: return "info";
  }
  return "unknown";
}

namespace codes {

std::span<const CodeInfo> all() {
  static constexpr std::array kAll{
      kFileUnreadable,
      kMalformedJson,
      kRootNotObject,
      kMissingField,
      kWrongType,
      kUnsupportedSchema,
      kUnknownField,
      kDuplicateKey,
      kInvalidValue,
      kEmptyList,
      kInvalidTensorId,
      kDuplicateTensorId,
      kInvalidRank,
      kInvalidDimension,
      kUnknownDType,
      kUnknownLayout,
      kStridesRankMismatch,
      kInvalidStride,
      kLayoutStrideMismatch,
      kTensorTooLarge,
      kStridesMayOverlap,
      kInvalidInit,
      kInitIgnored,
      kInvalidOpId,
      kDuplicateOpId,
      kUnsupportedOp,
      kWrongInputCount,
      kWrongOutputCount,
      kUnknownTensor,
      kMultipleProducers,
      kInPlaceOperation,
      kInvalidAttribute,
      kCycle,
      kUnusedTensor,
      kOutputNotProduced,
      kDTypeMismatch,
      kDTypeNotSupportedByOp,
      kOutputShapeMismatch,
      kNotBroadcastable,
      kRankNotSupportedByOp,
      kInnerDimMismatch,
      kNormParamShape,
      kOutputMayOverlap,
      kUnknownBackend,
      kOpNotSupportedByBackend,
      kDTypeNotSupportedByBackend,
      kLayoutNotSupportedByBackend,
      kBackendNotAllowed,
      kExecutionFailed,
      kMemoryLimit,
      kNonFiniteOutput,
      kRankNotSupportedByBackend,
      kInvalidBackendOption,
      kPluginLoadFailed,
      kValueMismatch,
      kNonFiniteMismatch,
      kInputsDiffer,
      kRunsNotComparable,
      kNondeterministic,
      kDivergenceLocalized,
      kInvalidResultFile,
      kDivergenceUnknown,
      kPossibleRegression,
      kRegression,
      kConditionsDiffer,
      kWorkloadsDiffer,
      kHighVariance,
      kFewIterations,
      kImprovement,
  };
  return kAll;
}

}  // namespace codes

Diagnostic& Diagnostics::report(const CodeInfo& info, std::string message, std::string path, json::SourcePos pos) {
  Diagnostic d;
  d.code = std::string(info.code);
  d.severity = info.severity;
  d.title = std::string(info.title);
  d.message = std::move(message);
  d.path = std::move(path);
  d.pos = pos;
  items_.push_back(std::move(d));
  return items_.back();
}

std::size_t Diagnostics::count(Severity severity) const {
  return static_cast<std::size_t>(
      std::count_if(items_.begin(), items_.end(), [severity](const Diagnostic& d) { return d.severity == severity; }));
}

namespace {

std::string join(const std::vector<std::string>& parts, std::string_view separator) {
  std::string out;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += separator;
    out += parts[i];
  }
  return out;
}

std::string json_string_array(const std::vector<std::string>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ",";
    out += json::quote(values[i]);
  }
  out += "]";
  return out;
}

}  // namespace

std::string format_text(const Diagnostic& d, std::string_view source_name) {
  std::string out(source_name);
  if (d.pos.line > 0) {
    out += ":" + std::to_string(d.pos.line) + ":" + std::to_string(d.pos.column);
  }
  out += ": ";
  out += to_string(d.severity);
  out += " " + d.code + ": " + d.message + "\n";
  if (!d.path.empty()) out += "  at:       " + d.path + "\n";
  if (!d.expected.empty()) out += "  expected: " + join(d.expected, ", ") + "\n";
  if (!d.received.empty()) out += "  received: " + join(d.received, ", ") + "\n";
  if (!d.hint.empty()) out += "  hint:     " + d.hint + "\n";
  return out;
}

std::string to_json(const Diagnostic& d) {
  std::string out = "{";
  out += "\"code\":" + json::quote(d.code);
  out += ",\"severity\":" + json::quote(to_string(d.severity));
  out += ",\"title\":" + json::quote(d.title);
  out += ",\"message\":" + json::quote(d.message);
  out += ",\"path\":" + json::quote(d.path);
  if (d.pos.line > 0) {
    out += ",\"line\":" + std::to_string(d.pos.line);
    out += ",\"column\":" + std::to_string(d.pos.column);
  } else {
    out += ",\"line\":null,\"column\":null";
  }
  out += ",\"expected\":" + json_string_array(d.expected);
  out += ",\"received\":" + json_string_array(d.received);
  out += ",\"hint\":" + json::quote(d.hint);
  out += "}";
  return out;
}

}  // namespace aixray
