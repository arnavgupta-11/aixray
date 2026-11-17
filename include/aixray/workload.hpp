// In-memory form of a validated workload manifest.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/operation.hpp"
#include "aixray/tensor.hpp"

namespace aixray {

inline constexpr std::string_view kSchemaVersion = "1.0";

struct Tolerance {
  double atol = 1e-5;
  double rtol = 1e-4;
};

struct Workload {
  std::string schema_version;
  std::string name;
  std::string description;
  std::uint64_t seed = 0;

  std::vector<TensorDescriptor> tensors;
  std::vector<Operation> operations;

  // Tensors read but never written by an operation (declaration order).
  std::vector<std::string> inputs;
  // Declared outputs, or (if none were declared) tensors written but never read.
  std::vector<std::string> outputs;
  bool outputs_declared = false;

  Tolerance tolerance;
  std::vector<std::string> required_backends;  // empty = any backend

  // Indices into `operations` in a valid, deterministic execution order.
  std::vector<std::size_t> execution_order;

  const TensorDescriptor* find_tensor(std::string_view id) const {
    for (const auto& t : tensors) {
      if (t.id == id) return &t;
    }
    return nullptr;
  }
};

}  // namespace aixray
