// Structured diagnostics with stable codes.
//
// Every code is listed in codes::all() and documented in
// docs/diagnostic-codes.md (a unit test enforces both). Codes are never
// reused or renumbered once released.
#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/json.hpp"

namespace aixray {

enum class Severity { Error, Warning, Info };

std::string_view to_string(Severity severity);

struct CodeInfo {
  std::string_view code;
  Severity severity;
  std::string_view title;
};

namespace codes {

// AXR-0xx: manifest file and document structure
inline constexpr CodeInfo kFileUnreadable{"AXR-001", Severity::Error, "Manifest file cannot be read"};
inline constexpr CodeInfo kMalformedJson{"AXR-002", Severity::Error, "Manifest is not valid JSON"};
inline constexpr CodeInfo kRootNotObject{"AXR-003", Severity::Error, "Manifest root is not a JSON object"};
inline constexpr CodeInfo kMissingField{"AXR-004", Severity::Error, "Required field is missing"};
inline constexpr CodeInfo kWrongType{"AXR-005", Severity::Error, "Field has the wrong type"};
inline constexpr CodeInfo kUnsupportedSchema{"AXR-006", Severity::Error, "Unsupported schema version"};
inline constexpr CodeInfo kUnknownField{"AXR-007", Severity::Warning, "Unknown field"};
inline constexpr CodeInfo kDuplicateKey{"AXR-008", Severity::Error, "Duplicate key in object"};
inline constexpr CodeInfo kInvalidValue{"AXR-009", Severity::Error, "Invalid field value"};
inline constexpr CodeInfo kEmptyList{"AXR-010", Severity::Error, "Required list is empty"};

// AXR-1xx: tensor descriptors
inline constexpr CodeInfo kInvalidTensorId{"AXR-101", Severity::Error, "Invalid tensor id"};
inline constexpr CodeInfo kDuplicateTensorId{"AXR-102", Severity::Error, "Duplicate tensor id"};
inline constexpr CodeInfo kInvalidRank{"AXR-103", Severity::Error, "Unsupported tensor rank"};
inline constexpr CodeInfo kInvalidDimension{"AXR-104", Severity::Error, "Invalid tensor dimension"};
inline constexpr CodeInfo kUnknownDType{"AXR-105", Severity::Error, "Unknown data type"};
inline constexpr CodeInfo kUnknownLayout{"AXR-106", Severity::Error, "Unknown tensor layout"};
inline constexpr CodeInfo kStridesRankMismatch{"AXR-107", Severity::Error, "Strides do not match tensor rank"};
inline constexpr CodeInfo kInvalidStride{"AXR-108", Severity::Error, "Invalid stride"};
inline constexpr CodeInfo kLayoutStrideMismatch{"AXR-109", Severity::Error, "Layout and strides disagree"};
inline constexpr CodeInfo kTensorTooLarge{"AXR-110", Severity::Error, "Tensor size overflows 64 bits"};
inline constexpr CodeInfo kStridesMayOverlap{"AXR-111", Severity::Warning, "Strides may make elements overlap"};

// AXR-2xx: operations and graph structure
inline constexpr CodeInfo kInvalidOpId{"AXR-201", Severity::Error, "Invalid operation id"};
inline constexpr CodeInfo kDuplicateOpId{"AXR-202", Severity::Error, "Duplicate operation id"};
inline constexpr CodeInfo kUnsupportedOp{"AXR-203", Severity::Error, "Unsupported operation type"};
inline constexpr CodeInfo kWrongInputCount{"AXR-204", Severity::Error, "Wrong number of inputs"};
inline constexpr CodeInfo kWrongOutputCount{"AXR-205", Severity::Error, "Wrong number of outputs"};
inline constexpr CodeInfo kUnknownTensor{"AXR-206", Severity::Error, "Reference to undeclared tensor"};
inline constexpr CodeInfo kMultipleProducers{"AXR-207", Severity::Error, "Tensor written by more than one operation"};
inline constexpr CodeInfo kInPlaceOperation{"AXR-208", Severity::Error, "Operation reads and writes the same tensor"};
inline constexpr CodeInfo kInvalidAttribute{"AXR-209", Severity::Error, "Invalid operation attribute"};
inline constexpr CodeInfo kCycle{"AXR-210", Severity::Error, "Dependency cycle"};
inline constexpr CodeInfo kUnusedTensor{"AXR-211", Severity::Warning, "Tensor is never used"};
inline constexpr CodeInfo kOutputNotProduced{"AXR-212", Severity::Error, "Declared output is not produced"};

// Every code defined above, in numeric order.
std::span<const CodeInfo> all();

}  // namespace codes

struct Diagnostic {
  std::string code;
  Severity severity = Severity::Error;
  std::string title;
  std::string message;
  std::string path;          // JSON Pointer (RFC 6901) into the manifest; "" = document root
  json::SourcePos pos;       // line 0 = unknown
  std::vector<std::string> expected;
  std::vector<std::string> received;
  std::string hint;
};

class Diagnostics {
 public:
  // Adds a diagnostic and returns it so callers can fill in details. The
  // reference is valid until the next call to report().
  Diagnostic& report(const CodeInfo& info, std::string message, std::string path = {},
                     json::SourcePos pos = {});

  const std::vector<Diagnostic>& items() const { return items_; }
  std::size_t count(Severity severity) const;
  bool has_errors() const { return count(Severity::Error) > 0; }

 private:
  std::vector<Diagnostic> items_;
};

// Compiler-style multi-line rendering:
//   file.json:3:14: error AXR-104: <message>
//     at:       /tensors/0/shape/1
//     expected: ...
std::string format_text(const Diagnostic& diagnostic, std::string_view source_name);

// One JSON object (no trailing newline).
std::string to_json(const Diagnostic& diagnostic);

}  // namespace aixray
