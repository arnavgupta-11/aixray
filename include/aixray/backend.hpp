// Execution backend interface, capability descriptions and registry.
//
// A backend executes a whole workload. The execution engine allocates one
// HostTensor per workload tensor, fills the graph inputs, and hands them to
// the backend, which writes results in place. Backends that run on a device
// copy to and from device memory inside execute().
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aixray/diagnostics.hpp"
#include "aixray/host_tensor.hpp"
#include "aixray/workload.hpp"

namespace aixray {

struct BackendCapabilities {
  std::string name;
  std::string kind;         // "reference", "mock" or "accelerator"
  std::string description;

  // Operation types the backend implements, each with the dtypes it accepts.
  std::vector<std::pair<OpType, std::vector<DType>>> operations;

  bool strided_tensors = true;  // false: every tensor must be contiguous
  std::size_t max_rank = kMaxRank;
  std::int64_t max_tensor_bytes = 0;  // 0 = no limit
  std::int64_t max_total_bytes = 0;   // 0 = no limit
  bool deterministic = true;          // same inputs always give bit-identical outputs

  bool supports(OpType type) const;
  bool supports(OpType type, DType dtype) const;
  std::vector<DType> dtypes_for(OpType type) const;
};

struct ExecutionStatus {
  bool ok = true;
  std::string message;
  std::string failed_operation;  // operation id, if the failure is attributable to one

  static ExecutionStatus success() { return {}; }
  static ExecutionStatus failure(std::string message, std::string operation = {}) {
    return {false, std::move(message), std::move(operation)};
  }
};

class Backend {
 public:
  virtual ~Backend() = default;

  virtual const BackendCapabilities& capabilities() const = 0;

  // Runs every operation of `workload` in workload.execution_order.
  // `tensors` is parallel to workload.tensors: graph inputs hold their
  // values, every other tensor is zero-filled. Must not throw for
  // workloads that passed check_backend_support(); report failures
  // through the returned status instead.
  virtual ExecutionStatus execute(const Workload& workload, std::vector<HostTensor>& tensors) = 0;
};

using BackendFactory = std::function<std::unique_ptr<Backend>()>;

class BackendRegistry {
 public:
  // Registry containing the backends compiled into this build ("cpu").
  static BackendRegistry with_builtin_backends();

  // Replaces an existing entry with the same name.
  void add(std::string name, BackendFactory factory);
  std::unique_ptr<Backend> create(std::string_view name) const;
  std::vector<std::string> names() const;

 private:
  std::vector<std::pair<std::string, BackendFactory>> entries_;
};

// Checks that `backend` can run `workload` (AXR-402 to AXR-409 except
// execution-time codes). Assumes manifest and contract validation passed.
void check_backend_support(const Workload& workload, const BackendCapabilities& backend, Diagnostics& diagnostics);

// The CPU reference backend: straightforward kernels for correctness, not speed.
std::unique_ptr<Backend> make_cpu_backend();

}  // namespace aixray
