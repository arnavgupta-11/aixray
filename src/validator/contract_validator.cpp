#include <algorithm>
#include <string>
#include <vector>

#include "aixray/contract.hpp"
#include "aixray/text.hpp"

namespace aixray {

bool is_floating(DType dtype) {
  return dtype == DType::F16 || dtype == DType::BF16 || dtype == DType::F32 || dtype == DType::F64;
}

std::optional<std::vector<std::int64_t>> broadcast_shapes(std::span<const std::int64_t> a,
                                                          std::span<const std::int64_t> b) {
  const std::size_t rank = std::max(a.size(), b.size());
  std::vector<std::int64_t> out(rank, 1);
  for (std::size_t i = 0; i < rank; ++i) {
    // Walk from the last dimension backwards.
    const std::int64_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
    const std::int64_t db = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (da != db && da != 1 && db != 1) return std::nullopt;
    out[rank - 1 - i] = da == 1 ? db : da;
  }
  return out;
}

std::size_t normalize_axis(std::int64_t axis, std::size_t rank) {
  const auto r = static_cast<std::int64_t>(rank);
  return static_cast<std::size_t>(axis < 0 ? axis + r : axis);
}

namespace {

std::string describe(const TensorDescriptor& t) {
  return t.id + " " + format_shape(t.shape) + " " + std::string(to_string(t.dtype));
}

class ContractChecker {
 public:
  ContractChecker(const Workload& w, Diagnostics& d) : w_(w), diag_(d) {}

  void check(std::size_t index) {
    const Operation& op = w_.operations[index];
    path_ = "/operations/" + std::to_string(index);
    op_ = &op;

    std::vector<const TensorDescriptor*> in;
    for (const auto& id : op.inputs) in.push_back(w_.find_tensor(id));
    const TensorDescriptor& out = *w_.find_tensor(op.outputs.front());

    if (!check_dtypes(in, out)) return;

    switch (op.type) {
      case OpType::Add:
      case OpType::Multiply: check_elementwise_binary(*in[0], *in[1], out); break;
      case OpType::MatMul: check_matmul(*in[0], *in[1], out); break;
      case OpType::ReLU:
      case OpType::Softmax: check_same_shape(*in[0], out); break;
      case OpType::LayerNorm: check_layernorm(in, out); break;
    }

    if (!provably_non_overlapping(out.shape, out.strides)) {
      auto& d = report(codes::kOutputMayOverlap, "Operation " + single_quoted(op.id) + " writes tensor " +
                                                     single_quoted(out.id) +
                                                     ", whose strides may map different indices to the same element");
      d.received = {"strides " + format_shape(out.strides)};
      d.hint = "an output must have one memory location per element; use non-overlapping strides";
    }
  }

 private:
  const Workload& w_;
  Diagnostics& diag_;
  const Operation* op_ = nullptr;
  std::string path_;

  Diagnostic& report(const CodeInfo& code, std::string message) {
    return diag_.report(code, std::move(message), path_, op_->source);
  }

  std::string op_label() const {
    return single_quoted(std::string(to_string(op_->type))) + " operation " + single_quoted(op_->id);
  }

  bool check_dtypes(const std::vector<const TensorDescriptor*>& in, const TensorDescriptor& out) {
    std::vector<const TensorDescriptor*> all = in;
    all.push_back(&out);
    for (const auto* t : all) {
      if (t->dtype == all.front()->dtype) continue;
      auto& d = report(codes::kDTypeMismatch, "Operands of " + op_label() + " have different data types");
      for (const auto* u : all) d.received.push_back(u->id + ": " + std::string(to_string(u->dtype)));
      d.expected = {"every input and the output have the same dtype"};
      d.hint = "schema 1.0 has no implicit type promotion; convert inputs to one dtype";
      return false;
    }
    const DType dtype = out.dtype;
    const bool needs_float = op_->type == OpType::Softmax || op_->type == OpType::LayerNorm;
    if (dtype == DType::Bool || (needs_float && !is_floating(dtype))) {
      auto& d = report(codes::kDTypeNotSupportedByOp,
                       std::string(to_string(dtype)) + " is not a valid data type for " + op_label());
      d.expected = {needs_float ? "a floating-point dtype (f16, bf16, f32, f64)" : "a numeric dtype (not bool)"};
      d.received = {std::string(to_string(dtype))};
      return false;
    }
    return true;
  }

  void expect_output_shape(const TensorDescriptor& out, const std::vector<std::int64_t>& expected) {
    if (out.shape == expected) return;
    auto& d = report(codes::kOutputShapeMismatch, "Output " + single_quoted(out.id) + " of " + op_label() +
                                                      " has shape " + format_shape(out.shape) +
                                                      ", but the operation produces " + format_shape(expected));
    d.expected = {format_shape(expected)};
    d.received = {format_shape(out.shape)};
  }

  void check_elementwise_binary(const TensorDescriptor& a, const TensorDescriptor& b, const TensorDescriptor& out) {
    const auto shape = broadcast_shapes(a.shape, b.shape);
    if (!shape) {
      auto& d = report(codes::kNotBroadcastable, "Inputs of " + op_label() + " cannot be broadcast together");
      d.expected = {"shapes that are equal or 1 in each right-aligned dimension"};
      d.received = {describe(a), describe(b)};
      return;
    }
    expect_output_shape(out, *shape);
  }

  void check_matmul(const TensorDescriptor& a, const TensorDescriptor& b, const TensorDescriptor& out) {
    if (a.rank() != 2 || b.rank() != 2) {
      auto& d = report(codes::kRankNotSupportedByOp, "Inputs of " + op_label() + " must both be 2-dimensional");
      d.expected = {"[M, K] x [K, N]"};
      d.received = {describe(a), describe(b)};
      d.hint = "batched matmul is not part of schema 1.0";
      return;
    }
    if (a.shape[1] != b.shape[0]) {
      auto& d = report(codes::kInnerDimMismatch, "Inner dimensions of " + op_label() + " differ: " +
                                                     std::to_string(a.shape[1]) + " vs " + std::to_string(b.shape[0]));
      d.expected = {"[M, K] x [K, N]"};
      d.received = {describe(a), describe(b)};
      return;
    }
    expect_output_shape(out, {a.shape[0], b.shape[1]});
  }

  void check_same_shape(const TensorDescriptor& x, const TensorDescriptor& out) { expect_output_shape(out, x.shape); }

  void check_layernorm(const std::vector<const TensorDescriptor*>& in, const TensorDescriptor& out) {
    const TensorDescriptor& x = *in[0];
    expect_output_shape(out, x.shape);
    if (in.size() != 3) return;
    const std::size_t axis = normalize_axis(op_->attributes.axis, x.rank());
    const std::vector<std::int64_t> expected{x.shape[axis]};
    for (std::size_t k = 1; k < 3; ++k) {
      if (in[k]->shape == expected) continue;
      auto& d = report(codes::kNormParamShape, std::string(k == 1 ? "Scale (gamma) " : "Shift (beta) ") +
                                                   single_quoted(in[k]->id) + " of " + op_label() +
                                                   " must have shape " + format_shape(expected) + " to match axis " +
                                                   std::to_string(op_->attributes.axis) + " of " + single_quoted(x.id));
      d.expected = {format_shape(expected)};
      d.received = {format_shape(in[k]->shape)};
    }
  }
};

}  // namespace

void validate_contracts(const Workload& workload, Diagnostics& diagnostics) {
  ContractChecker checker(workload, diagnostics);
  for (std::size_t i = 0; i < workload.operations.size(); ++i) checker.check(i);
}

}  // namespace aixray
