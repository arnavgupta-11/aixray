// Property-based workload generation (fuzzing) and failure minimization.
//
// The fuzzer derives every case from (base workload, fuzz seed, case index),
// so the same command always generates the same cases. Each case is a variant
// of the base workload:
//   - shapes: every distinct dimension size is remapped consistently (so
//     matching dimensions, e.g. a matmul's K, stay matched) to boundary sizes
//     (1, 2, 3, odd, powers of two and their neighbours) or random sizes;
//     layouts keep their dimension order (a transposed view stays transposed);
//   - values: inputs get edge constants (0, -0, tiny, huge, denormal),
//     wide-range uniforms, or large-offset normals;
//   - the workload seed changes every case.
// Each case is validated, run on the reference and the candidate, and
// compared. Failures are saved as standalone manifests; the first one is
// minimized (fewer operations, smaller dimensions, simpler values) while it
// keeps failing the same way.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/comparison.hpp"
#include "aixray/workload.hpp"

namespace aixray {

struct FuzzOptions {
  std::uint64_t seed = 0;
  int cases = 100;
  std::int64_t max_dim = 32;
  std::int64_t max_elements = 1 << 16;  // per tensor
  bool vary_shapes = true;
  bool vary_values = true;
  bool minimize = true;
  int max_minimize_evaluations = 300;
  std::optional<Tolerance> tolerance;
};

enum class FuzzOutcome { Pass, Fail, Invalid, Error };
std::string_view to_string(FuzzOutcome outcome);

struct FuzzCase {
  int index = 0;
  std::uint64_t case_seed = 0;
  std::string mutation;               // what was changed, in words
  FuzzOutcome outcome = FuzzOutcome::Pass;
  std::vector<std::string> codes;     // error codes reported for the case
  std::string divergent_operation;    // from attribution, when localized
  Workload workload;
};

struct MinimizeResult {
  Workload workload;
  int evaluations = 0;
  std::vector<std::string> steps;     // each accepted simplification
};

struct FuzzReport {
  FuzzOptions options;
  std::string reference;
  std::string candidate;
  int passed = 0;
  int failed = 0;
  int invalid = 0;
  int errors = 0;
  std::map<std::string, int> invalid_codes;  // why generated cases were invalid
  std::vector<FuzzCase> failures;            // every failing case, in order
  std::optional<MinimizeResult> minimized;   // of the first failure
  double elapsed_ms = 0.0;
};

// Round-trips through the manifest format to recompute derived fields
// (execution order, inputs, outputs). nullopt if the workload is invalid.
std::optional<Workload> reparse(const Workload& workload);

// One generated variant. May be invalid; callers validate it.
Workload mutate_workload(const Workload& base, std::uint64_t case_seed, const FuzzOptions& options,
                         std::string& description);

// The sub-workload that computes `tensor_id`: its producing operations and
// their ancestors only, with `tensor_id` as the single output.
std::optional<Workload> prune_to(const Workload& workload, const std::string& tensor_id);

// Greedy delta-debugging style reduction. `still_fails` must return true for
// the input workload.
MinimizeResult minimize_failure(const Workload& failing, const std::function<bool(const Workload&)>& still_fails,
                                int max_evaluations);

FuzzReport run_fuzz(const Workload& base, Backend& reference, Backend& candidate, const FuzzOptions& options);

// "aixray.fuzz.v1" document. `saved` maps case index (-1 = minimized) to the
// file it was saved as, if any.
std::string fuzz_json(const std::string& manifest_path, const Workload& base, const FuzzReport& report,
                      const std::map<int, std::string>& saved, const std::string& reproduce);

}  // namespace aixray
