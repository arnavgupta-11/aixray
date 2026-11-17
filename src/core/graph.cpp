#include "aixray/graph.hpp"

#include <functional>
#include <queue>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace aixray {

GraphInfo analyze_graph(const std::vector<TensorDescriptor>& tensors,
                        const std::vector<Operation>& operations) {
  GraphInfo info;
  const std::size_t n = operations.size();

  std::unordered_map<std::string_view, std::size_t> producer;
  for (std::size_t i = 0; i < n; ++i) {
    for (const auto& out : operations[i].outputs) producer.emplace(out, i);
  }

  std::unordered_set<std::string_view> consumed;
  std::vector<std::vector<std::size_t>> users(n);
  std::vector<std::size_t> pending(n, 0);
  for (std::size_t j = 0; j < n; ++j) {
    for (const auto& in : operations[j].inputs) {
      consumed.insert(in);
      if (auto it = producer.find(in); it != producer.end()) {
        users[it->second].push_back(j);
        ++pending[j];
      }
    }
  }

  std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
  for (std::size_t i = 0; i < n; ++i) {
    if (pending[i] == 0) ready.push(i);
  }
  while (!ready.empty()) {
    const std::size_t i = ready.top();
    ready.pop();
    info.topological_order.push_back(i);
    for (const std::size_t j : users[i]) {
      if (--pending[j] == 0) ready.push(j);
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (pending[i] > 0) info.unordered_operations.push_back(i);
  }

  for (const auto& tensor : tensors) {
    const bool produced = producer.contains(tensor.id);
    const bool used = consumed.contains(tensor.id);
    if (used && !produced) info.graph_inputs.push_back(tensor.id);
    if (produced && !used) info.graph_outputs.push_back(tensor.id);
  }
  return info;
}

}  // namespace aixray
