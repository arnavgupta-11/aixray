// Workload manifest loading and validation (schema 1.0).
//
// Validation runs in two phases. The structural phase checks every field it
// can and keeps going after errors, so one run reports as many independent
// problems as possible. The graph phase (references, producers, cycles,
// outputs) runs only when the structural phase found no errors, to avoid
// cascades of follow-on diagnostics.
//
// Operation contracts (shape, dtype and layout compatibility of inputs) are
// not checked here; they belong to the contract validator (Milestone 2).
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "aixray/diagnostics.hpp"
#include "aixray/workload.hpp"

namespace aixray {

inline constexpr std::size_t kMaxManifestBytes = 64ull * 1024 * 1024;

struct ManifestResult {
  // Present only when there are no error-severity diagnostics.
  std::optional<Workload> workload;
  std::vector<Diagnostic> diagnostics;

  bool ok() const { return workload.has_value(); }
};

ManifestResult parse_manifest(std::string_view json_text);
ManifestResult load_manifest(const std::filesystem::path& path);

}  // namespace aixray
