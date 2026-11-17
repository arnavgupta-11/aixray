#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "aixray/cpu_kernels.hpp"

using namespace aixray;

namespace {

HostTensor tensor(std::vector<std::int64_t> shape, std::vector<double> values, DType dtype = DType::F32,
                  std::vector<std::int64_t> strides = {}) {
  TensorDescriptor d;
  d.id = "t";
  d.dtype = dtype;
  d.shape = std::move(shape);
  d.strides = strides.empty() ? row_major_strides(d.shape) : std::move(strides);
  d.layout = is_row_major(d.shape, d.strides) ? Layout::Contiguous : Layout::Strided;
  HostTensor t(d);
  if (!values.empty()) t.set_logical_values(values);
  return t;
}

std::vector<double> run(OpType type, std::vector<const HostTensor*> inputs, HostTensor& out, OpAttributes attrs = {}) {
  Operation op;
  op.id = "op";
  op.type = type;
  op.attributes = attrs;
  cpu::run_operation(op, inputs, out);
  return out.logical_values();
}

void expect_near(const std::vector<double>& actual, const std::vector<double>& expected, double tol = 1e-6) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i) EXPECT_LT(std::fabs(actual[i] - expected[i]), tol);
}

}  // namespace

TEST(CpuKernels, AddAndMultiplyBroadcast) {
  HostTensor a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  HostTensor b = tensor({3}, {10, 20, 30});
  HostTensor out = tensor({2, 3}, {});
  EXPECT_EQ(run(OpType::Add, {&a, &b}, out), (std::vector<double>{11, 22, 33, 14, 25, 36}));
  HostTensor col = tensor({2, 1}, {2, 3});
  EXPECT_EQ(run(OpType::Multiply, {&a, &col}, out), (std::vector<double>{2, 4, 6, 12, 15, 18}));
}

TEST(CpuKernels, MatMul) {
  HostTensor a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  HostTensor b = tensor({3, 2}, {7, 8, 9, 10, 11, 12});
  HostTensor out = tensor({2, 2}, {});
  EXPECT_EQ(run(OpType::MatMul, {&a, &b}, out), (std::vector<double>{58, 64, 139, 154}));
}

TEST(CpuKernels, MatMulWithTransposedAndStridedOperands) {
  // Same logical A as above, stored column-major; output stored with padding.
  HostTensor a = tensor({2, 3}, {1, 2, 3, 4, 5, 6}, DType::F32, {1, 2});
  HostTensor b = tensor({3, 2}, {7, 8, 9, 10, 11, 12}, DType::F32, {4, 1});
  HostTensor out = tensor({2, 2}, {}, DType::F32, {5, 2});
  EXPECT_EQ(run(OpType::MatMul, {&a, &b}, out), (std::vector<double>{58, 64, 139, 154}));
}

TEST(CpuKernels, ReluPropagatesNaN) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  HostTensor x = tensor({4}, {-1, 0, 2.5, nan});
  HostTensor out = tensor({4}, {});
  const auto y = run(OpType::ReLU, {&x}, out);
  EXPECT_EQ(y[0], 0.0);
  EXPECT_EQ(y[1], 0.0);
  EXPECT_EQ(y[2], 2.5);
  EXPECT_TRUE(std::isnan(y[3]));
}

TEST(CpuKernels, SoftmaxLastAxisAndAxis0) {
  HostTensor x = tensor({2, 3}, {1, 2, 3, 1000, 1000, 1000}, DType::F64);
  HostTensor out = tensor({2, 3}, {}, DType::F64);
  const double e1 = std::exp(1.0), e2 = std::exp(2.0), e3 = std::exp(3.0), s = e1 + e2 + e3;
  expect_near(run(OpType::Softmax, {&x}, out), {e1 / s, e2 / s, e3 / s, 1.0 / 3, 1.0 / 3, 1.0 / 3}, 1e-15);

  OpAttributes axis0;
  axis0.axis = 0;
  HostTensor small = tensor({2, 2}, {0, 1, 0, 1}, DType::F64);
  HostTensor out2 = tensor({2, 2}, {}, DType::F64);
  expect_near(run(OpType::Softmax, {&small}, out2, axis0), {0.5, 0.5, 0.5, 0.5}, 1e-15);
}

TEST(CpuKernels, SoftmaxNaNAndInfinity) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  HostTensor x = tensor({2, 2}, {nan, 1, inf, 1});
  HostTensor out = tensor({2, 2}, {});
  for (const double v : run(OpType::Softmax, {&x}, out)) EXPECT_TRUE(std::isnan(v));
}

TEST(CpuKernels, LayerNorm) {
  HostTensor x = tensor({1, 4}, {1, 2, 3, 4}, DType::F64);
  HostTensor out = tensor({1, 4}, {}, DType::F64);
  OpAttributes attrs;
  attrs.epsilon = 0.0;
  // mean 2.5, population variance 1.25
  const double s = std::sqrt(1.25);
  expect_near(run(OpType::LayerNorm, {&x}, out, attrs), {-1.5 / s, -0.5 / s, 0.5 / s, 1.5 / s}, 1e-15);

  HostTensor g = tensor({4}, {1, 2, 1, 2}, DType::F64);
  HostTensor b = tensor({4}, {0, 0, 10, 10}, DType::F64);
  expect_near(run(OpType::LayerNorm, {&x, &g, &b}, out, attrs), {-1.5 / s, -1.0 / s, 10 + 0.5 / s, 10 + 3.0 / s},
              1e-14);
}

TEST(CpuKernels, MatMulAccumulatesInDouble) {
  // 1e8 + 1 - 1e8 in float accumulation loses the 1; double keeps it.
  HostTensor a = tensor({1, 3}, {1e8, 1, -1e8});
  HostTensor b = tensor({3, 1}, {1, 1, 1});
  HostTensor out = tensor({1, 1}, {});
  EXPECT_EQ(run(OpType::MatMul, {&a, &b}, out), (std::vector<double>{1.0}));
}

TEST(CpuKernels, RejectsUnsupportedDType) {
  HostTensor x = tensor({2}, {1, 2}, DType::I32);
  HostTensor out = tensor({2}, {}, DType::I32);
  Operation op;
  op.type = OpType::ReLU;
  bool threw = false;
  try {
    cpu::run_operation(op, {&x}, out);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

TEST(HostTensorTest, StorageCoversStridesAndIsAligned) {
  HostTensor padded = tensor({4, 8}, {}, DType::F32, {10, 1});
  EXPECT_EQ(padded.storage_elements(), 38);
  EXPECT_EQ(padded.element_count(), 32);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(padded.data()) % kHostAlignment, 0u);
  HostTensor copy = padded.clone();
  EXPECT_EQ(copy.storage_bytes(), padded.storage_bytes());
}
