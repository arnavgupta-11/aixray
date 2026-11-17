// Dataflow analysis of a workload's operations.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "aixray/operation.hpp"
#include "aixray/tensor.hpp"

namespace aixray {

struct GraphInfo {
  // Indices into the operation list, in a valid execution order. Among
  // operations that are ready at the same time, declaration order wins, so
  // the order is deterministic.
  std::vector<std::size_t> topological_order;
  // Operations that could not be ordered because they are part of, or depend
  // on, a dependency cycle. Empty for a valid graph.
  std::vector<std::size_t> unordered_operations;
  // Tensors consumed but never produced, in tensor declaration order.
  std::vector<std::string> graph_inputs;
  // Tensors produced but never consumed, in tensor declaration order.
  std::vector<std::string> graph_outputs;
};

// Precondition: every tensor referenced by an operation is declared.
GraphInfo analyze_graph(const std::vector<TensorDescriptor>& tensors,
                        const std::vector<Operation>& operations);

}  // namespace aixray
