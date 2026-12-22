// Differential comparison of a candidate run against a reference run, with
// failure attribution (which operation first produced a wrong result).
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/diagnostics.hpp"
#include "aixray/execution.hpp"
#include "aixray/host_tensor.hpp"
#include "aixray/workload.hpp"

namespace aixray {

// An element matches when both are NaN, both are the same infinity, or both
// are finite and |candidate - reference| <= atol + rtol * |reference|.
bool values_match(double reference, double candidate, const Tolerance& tolerance);

struct TensorComparison {
  std::string id;
  TensorRole role = TensorRole::Intermediate;
  std::int64_t count = 0;
  std::int64_t mismatches = 0;             // finite values outside tolerance
  std::int64_t non_finite_mismatches = 0;  // NaN/Inf present in one run only (or different infinities)
  double max_abs_error = 0.0;              // over elements where both are finite
  double max_rel_error = 0.0;
  // The worst element: largest violation of the tolerance (or the first
  // non-finite mismatch), with its multi-index and both values.
  std::vector<std::int64_t> worst_index;
  double worst_reference = 0.0;
  double worst_candidate = 0.0;

  bool pass() const { return mismatches == 0 && non_finite_mismatches == 0; }
};

struct Attribution {
  enum class Status { NoDivergence, Localized, Unknown };
  Status status = Status::NoDivergence;
  std::string operation;                // set when Localized
  std::vector<std::string> facts;       // observations backed by the comparison
  std::vector<std::string> hypotheses;  // possible causes, explicitly unverified
};

std::string_view to_string(Attribution::Status status);

struct ComparisonResult {
  std::string reference_backend;
  std::string candidate_backend;
  Tolerance tolerance;
  std::vector<TensorComparison> tensors;  // parallel to Workload::tensors
  Attribution attribution;
  std::vector<Diagnostic> diagnostics;
  bool executed = false;  // both runs completed

  bool pass() const;
};

// Compares two completed runs of the same workload. `reference` and
// `candidate` are parallel to workload.tensors.
ComparisonResult compare_tensors(const Workload& workload, const std::vector<HostTensor>& reference,
                                 const std::vector<HostTensor>& candidate, const Tolerance& tolerance);

struct CompareOptions {
  std::optional<Tolerance> tolerance;  // default: the workload's checks
  int repeat = 1;                      // run each backend this many times to detect nondeterminism
};

// Runs both backends on the workload and compares them. Validation,
// execution failures and nondeterminism are reported as diagnostics.
ComparisonResult compare_backends(const Workload& workload, Backend& reference, Backend& candidate,
                                  const CompareOptions& options);

// Loads an "aixray.run.v1" file (written by `aixray run --output`) into host
// tensors parallel to workload.tensors. Reports AXR-507/AXR-504 on problems.
std::optional<std::vector<HostTensor>> load_run_tensors(const std::filesystem::path& path, const Workload& workload,
                                                        Diagnostics& diagnostics, std::string* backend_name);

// "aixray.compare.v1" document.
std::string comparison_json(const std::string& manifest_path, const Workload& workload, const ComparisonResult& result,
                            const std::string& reproduce);

}  // namespace aixray
