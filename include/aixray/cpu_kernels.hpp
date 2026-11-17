// CPU reference kernels.
//
// These favour clarity and numerical accuracy over speed:
// - every tensor is addressed through its strides, so any valid layout works;
// - matmul, softmax and layernorm accumulate in double and round once to the
//   output dtype;
// - add and multiply follow NumPy broadcasting;
// - NaN propagates (relu(NaN) = NaN; a softmax slice containing NaN is all NaN).
//
// Implemented for f32 and f64. Other dtypes throw std::invalid_argument.
#pragma once

#include <cstddef>
#include <vector>

#include "aixray/host_tensor.hpp"
#include "aixray/operation.hpp"

namespace aixray::cpu {

// Runs one operation. `inputs` are in the operation's input order.
// Preconditions: contract validation passed for this operation.
void run_operation(const Operation& op, const std::vector<const HostTensor*>& inputs, HostTensor& output);

}  // namespace aixray::cpu
