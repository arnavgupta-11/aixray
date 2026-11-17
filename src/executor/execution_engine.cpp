#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>

#include "aixray/contract.hpp"
#include "aixray/execution.hpp"
#include "aixray/manifest.hpp"
#include "aixray/random.hpp"

namespace aixray {

std::string_view to_string(TensorRole role) {
  switch (role) {
    case TensorRole::Input: return "input";
    case TensorRole::Intermediate: return "intermediate";
    case TensorRole::Output: return "output";
    case TensorRole::Unused: return "unused";
  }
  return "unknown";
}

TensorRole role_of(const Workload& w, std::size_t tensor_index) {
  const std::string& id = w.tensors[tensor_index].id;
  if (std::find(w.outputs.begin(), w.outputs.end(), id) != w.outputs.end()) return TensorRole::Output;
  if (std::find(w.inputs.begin(), w.inputs.end(), id) != w.inputs.end()) return TensorRole::Input;
  for (const auto& op : w.operations) {
    if (std::find(op.outputs.begin(), op.outputs.end(), id) != op.outputs.end()) return TensorRole::Intermediate;
  }
  return TensorRole::Unused;
}

TensorStats compute_stats(const HostTensor& tensor) {
  TensorStats stats;
  const TensorDescriptor& d = tensor.descriptor();
  const std::size_t size = element_size(d.dtype);
  const bool numeric = d.dtype != DType::F16 && d.dtype != DType::BF16;

  std::uint64_t hash = 0xcbf29ce484222325ull;
  double sum = 0.0;
  std::int64_t finite = 0;
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();

  for_each_index(d.shape, [&](std::span<const std::int64_t> index) {
    const std::int64_t offset = tensor.offset_of(index);
    const std::byte* bytes = tensor.data() + static_cast<std::size_t>(offset) * size;
    for (std::size_t b = 0; b < size; ++b) {
      hash ^= static_cast<std::uint8_t>(bytes[b]);
      hash *= 0x100000001b3ull;
    }
    ++stats.count;
    if (!numeric) return;
    const double v = tensor.load(offset);
    if (std::isnan(v)) {
      ++stats.nan_count;
    } else if (std::isinf(v)) {
      ++stats.inf_count;
    } else {
      ++finite;
      sum += v;
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
  });

  if (finite > 0) {
    stats.min = lo;
    stats.max = hi;
    stats.mean = sum / static_cast<double>(finite);
  }
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(hash));
  stats.checksum = buf;
  return stats;
}

void validate_workload(const Workload& workload, const BackendCapabilities* backend, Diagnostics& diagnostics) {
  Diagnostics contracts;
  validate_contracts(workload, contracts);
  diagnostics.append(contracts.items());
  // Capability checks assume valid contracts (e.g. one dtype per operation).
  if (backend != nullptr && !contracts.has_errors()) check_backend_support(workload, *backend, diagnostics);
}

ValidationResult validate_workload_file(const std::filesystem::path& manifest, const BackendCapabilities* backend) {
  ManifestResult parsed = load_manifest(manifest);
  ValidationResult result;
  Diagnostics diagnostics;
  diagnostics.append(parsed.diagnostics);
  if (parsed.workload) {
    validate_workload(*parsed.workload, backend, diagnostics);
    if (!diagnostics.has_errors()) result.workload = std::move(parsed.workload);
  }
  result.diagnostics = diagnostics.items();
  return result;
}

bool RunResult::ok() const {
  return executed && std::none_of(diagnostics.begin(), diagnostics.end(),
                                  [](const Diagnostic& d) { return d.severity == Severity::Error; });
}

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

RunResult run_workload(const Workload& workload, Backend& backend) {
  RunResult result;
  result.backend = backend.capabilities().name;

  Diagnostics diagnostics;
  validate_workload(workload, &backend.capabilities(), diagnostics);
  if (diagnostics.has_errors()) {
    result.diagnostics = diagnostics.items();
    return result;
  }

  // Allocate every tensor and generate the graph inputs.
  const auto generation_start = std::chrono::steady_clock::now();
  std::vector<HostTensor> tensors;
  tensors.reserve(workload.tensors.size());
  for (std::size_t i = 0; i < workload.tensors.size(); ++i) {
    tensors.emplace_back(workload.tensors[i]);
    if (role_of(workload, i) == TensorRole::Input) fill_input(tensors.back(), workload.seed);
  }
  result.input_generation_ms = elapsed_ms(generation_start);

  const auto execution_start = std::chrono::steady_clock::now();
  ExecutionStatus status;
  try {
    status = backend.execute(workload, tensors);
  } catch (const std::exception& e) {
    status = ExecutionStatus::failure(std::string("unexpected exception: ") + e.what());
  } catch (...) {
    status = ExecutionStatus::failure("unexpected non-standard exception");
  }
  result.execution_ms = elapsed_ms(execution_start);

  if (!status.ok) {
    std::string path;
    json::SourcePos pos;
    for (std::size_t i = 0; i < workload.operations.size(); ++i) {
      if (workload.operations[i].id == status.failed_operation) {
        path = "/operations/" + std::to_string(i);
        pos = workload.operations[i].source;
      }
    }
    auto& d = diagnostics.report(codes::kExecutionFailed,
                                 "Backend '" + result.backend + "' failed" +
                                     (status.failed_operation.empty() ? "" : " in operation '" + status.failed_operation + "'") +
                                     ": " + status.message,
                                 path, pos);
    d.hint = "this is a backend error, not a manifest error; report it with the manifest and seed";
    result.diagnostics = diagnostics.items();
    return result;
  }

  result.executed = true;
  for (std::size_t i = 0; i < workload.tensors.size(); ++i) {
    if (role_of(workload, i) != TensorRole::Output) continue;
    const TensorStats stats = compute_stats(tensors[i]);
    if (stats.nan_count == 0 && stats.inf_count == 0) continue;
    auto& d = diagnostics.report(codes::kNonFiniteOutput,
                                 "Output '" + workload.tensors[i].id + "' contains " + std::to_string(stats.nan_count) +
                                     " NaN and " + std::to_string(stats.inf_count) + " infinite value(s) out of " +
                                     std::to_string(stats.count),
                                 "/tensors/" + std::to_string(i), workload.tensors[i].source);
    d.hint = "inspect intermediate tensors with --output to find where non-finite values first appear";
  }
  result.tensors = std::move(tensors);
  result.diagnostics = diagnostics.items();
  return result;
}

}  // namespace aixray
