#include "aixray/operation.hpp"

#include <array>

namespace aixray {

namespace {

// Order must match the OpType enumerators.
constexpr std::array<std::string_view, 6> kOpNames{"add", "multiply", "matmul", "relu", "softmax", "layernorm"};

constexpr std::array<OpType, 6> kOpTypes{OpType::Add,  OpType::Multiply, OpType::MatMul,
                                         OpType::ReLU, OpType::Softmax,  OpType::LayerNorm};
static_assert(kOpTypes.size() == kOpNames.size());

constexpr std::array<std::string_view, 1> kAxis{"axis"};
constexpr std::array<std::string_view, 2> kAxisEpsilon{"axis", "epsilon"};

}  // namespace

std::optional<OpType> parse_op_type(std::string_view name) {
  for (std::size_t i = 0; i < kOpNames.size(); ++i) {
    if (kOpNames[i] == name) return static_cast<OpType>(i);
  }
  return std::nullopt;
}

std::string_view to_string(OpType type) { return kOpNames[static_cast<std::size_t>(type)]; }

std::span<const std::string_view> op_type_names() { return kOpNames; }

std::span<const OpType> all_op_types() { return kOpTypes; }

Arity arity(OpType type) {
  switch (type) {
    case OpType::Add:
    case OpType::Multiply:
    case OpType::MatMul: return {2, 2, 1};
    case OpType::ReLU:
    case OpType::Softmax: return {1, 1, 1};
    case OpType::LayerNorm: return {1, 3, 1};
  }
  return {0, 0, 0};
}

std::span<const std::string_view> allowed_attributes(OpType type) {
  switch (type) {
    case OpType::Softmax: return kAxis;
    case OpType::LayerNorm: return kAxisEpsilon;
    case OpType::Add:
    case OpType::Multiply:
    case OpType::MatMul:
    case OpType::ReLU: return {};
  }
  return {};
}

}  // namespace aixray
