// Execution engine: validation, input generation, execution and result
// collection for one workload on one backend.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/diagnostics.hpp"
#include "aixray/host_tensor.hpp"
#include "aixray/workload.hpp"

namespace aixray {

enum class TensorRole { Input, Intermediate, Output, Unused };

std::string_view to_string(TensorRole role);
TensorRole role_of(const Workload& workload, std::size_t tensor_index);

struct TensorStats {
  std::int64_t count = 0;
  std::int64_t nan_count = 0;
  std::int64_t inf_count = 0;
  // Over finite values only; 0 when there are none.
  double min = 0.0;
  double max = 0.0;
  double mean = 0.0;
  // FNV-1a 64 over the raw element bytes in row-major order, as 16 hex digits.
  // Identical checksums mean bit-identical values.
  std::string checksum;
};

TensorStats compute_stats(const HostTensor& tensor);

// Manifest validation plus contract validation, and backend capability checks
// when `backend` is given.
struct ValidationResult {
  std::optional<Workload> workload;  // present only without errors
  std::vector<Diagnostic> diagnostics;
  bool ok() const { return workload.has_value(); }
};

ValidationResult validate_workload_file(const std::filesystem::path& manifest, const BackendCapabilities* backend);

// Contract + capability checks for an already parsed workload.
void validate_workload(const Workload& workload, const BackendCapabilities* backend, Diagnostics& diagnostics);

struct RunResult {
  std::vector<Diagnostic> diagnostics;
  std::string backend;
  bool executed = false;
  // Parallel to Workload::tensors when executed; empty otherwise.
  std::vector<HostTensor> tensors;
  double input_generation_ms = 0.0;
  double execution_ms = 0.0;

  bool ok() const;
};

// Validates `workload` against `backend`, generates the graph inputs from the
// workload seed, executes, and checks outputs for NaN/Inf (AXR-408).
RunResult run_workload(const Workload& workload, Backend& backend);

}  // namespace aixray
