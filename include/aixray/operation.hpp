// Operation types supported by schema 1.0 and their structural signatures.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/json.hpp"

namespace aixray {

enum class OpType { Add, Multiply, MatMul, ReLU, Softmax, LayerNorm };

// Manifest names are lowercase: "add", "multiply", "matmul", "relu",
// "softmax", "layernorm".
std::optional<OpType> parse_op_type(std::string_view name);
std::string_view to_string(OpType type);
std::span<const std::string_view> op_type_names();
// Every operation type, in declaration order.
std::span<const OpType> all_op_types();

struct Arity {
  std::size_t min_inputs;
  std::size_t max_inputs;
  std::size_t outputs;
};

// add, multiply, matmul: 2 -> 1.  relu, softmax: 1 -> 1.
// layernorm: 1 (x) or 3 (x, gamma, beta) -> 1.
Arity arity(OpType type);

// Attribute names an operation type accepts.
std::span<const std::string_view> allowed_attributes(OpType type);

struct OpAttributes {
  std::int64_t axis = -1;  // softmax, layernorm
  double epsilon = 1e-5;   // layernorm
};

struct Operation {
  std::string id;
  OpType type = OpType::Add;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  OpAttributes attributes;
  json::SourcePos source;  // position of the operation object in the manifest
};

}  // namespace aixray
