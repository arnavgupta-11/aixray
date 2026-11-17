#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "aixray/graph.hpp"

using namespace aixray;

namespace {

TensorDescriptor tensor(const std::string& id) {
  TensorDescriptor t;
  t.id = id;
  t.shape = {2, 2};
  t.strides = {2, 1};
  return t;
}

Operation op(const std::string& id, OpType type, std::vector<std::string> in, std::vector<std::string> out) {
  Operation o;
  o.id = id;
  o.type = type;
  o.inputs = std::move(in);
  o.outputs = std::move(out);
  return o;
}

}  // namespace

TEST(Graph, OrdersOperationsDeclaredOutOfOrder) {
  std::vector<TensorDescriptor> tensors{tensor("A"), tensor("B"), tensor("C"), tensor("D")};
  // op "second" consumes what "first" produces but is declared before it.
  std::vector<Operation> ops{op("second", OpType::ReLU, {"B"}, {"C"}), op("first", OpType::Add, {"A", "A"}, {"B"}),
                             op("third", OpType::Multiply, {"C", "B"}, {"D"})};
  const GraphInfo g = analyze_graph(tensors, ops);
  EXPECT_TRUE(g.unordered_operations.empty());
  EXPECT_EQ(g.topological_order, (std::vector<std::size_t>{1, 0, 2}));
  EXPECT_EQ(g.graph_inputs, (std::vector<std::string>{"A"}));
  EXPECT_EQ(g.graph_outputs, (std::vector<std::string>{"D"}));
}

TEST(Graph, IndependentOperationsKeepDeclarationOrder) {
  std::vector<TensorDescriptor> tensors{tensor("A"), tensor("B"), tensor("C")};
  std::vector<Operation> ops{op("x", OpType::ReLU, {"A"}, {"B"}), op("y", OpType::ReLU, {"A"}, {"C"})};
  const GraphInfo g = analyze_graph(tensors, ops);
  EXPECT_EQ(g.topological_order, (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(g.graph_outputs, (std::vector<std::string>{"B", "C"}));
}

TEST(Graph, DetectsCycleAndDownstreamOperations) {
  std::vector<TensorDescriptor> tensors{tensor("A"), tensor("B"), tensor("C"), tensor("D")};
  std::vector<Operation> ops{op("p", OpType::Add, {"A", "C"}, {"B"}), op("q", OpType::ReLU, {"B"}, {"C"}),
                             op("r", OpType::ReLU, {"C"}, {"D"})};
  const GraphInfo g = analyze_graph(tensors, ops);
  EXPECT_TRUE(g.topological_order.empty());
  EXPECT_EQ(g.unordered_operations, (std::vector<std::size_t>{0, 1, 2}));
}
