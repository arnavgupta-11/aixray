#include <gtest/gtest.h>

#include <cmath>

#include "aixray/random.hpp"

using namespace aixray;

// Golden values pin the generator so input values never change silently
// between releases or platforms. They match python/aixray/rng.py.
TEST(Random, XoshiroGoldenValues) {
  Xoshiro256 rng(0);
  EXPECT_EQ(rng.next(), 0x99ec5f36cb75f2b4ull);
  EXPECT_EQ(rng.next(), 0xbf6e1f784956452aull);
  EXPECT_EQ(rng.next(), 0x1a5f849d4933e6e0ull);
}

TEST(Random, TensorStreamGoldenValues) {
  EXPECT_EQ(tensor_stream_seed(42, "A"), 0xc80fb939281f3e92ull);
  Xoshiro256 rng(tensor_stream_seed(42, "A"));
  EXPECT_DOUBLE_EQ(-1.0 + 2.0 * rng.uniform01(), -0.028147553707652095);
  EXPECT_DOUBLE_EQ(-1.0 + 2.0 * rng.uniform01(), 0.8282385118702005);
}

TEST(Random, StreamsDependOnSeedAndId) {
  EXPECT_NE(tensor_stream_seed(1, "A"), tensor_stream_seed(2, "A"));
  EXPECT_NE(tensor_stream_seed(1, "A"), tensor_stream_seed(1, "B"));
}

TEST(Random, Uniform01Range) {
  Xoshiro256 rng(7);
  for (int i = 0; i < 10000; ++i) {
    const double u = rng.uniform01();
    EXPECT_TRUE(u >= 0.0 && u < 1.0);
  }
}

namespace {

HostTensor make(std::vector<std::int64_t> shape, InitSpec init, std::string id = "t") {
  TensorDescriptor d;
  d.id = std::move(id);
  d.shape = std::move(shape);
  d.strides = row_major_strides(d.shape);
  d.init = init;
  return HostTensor(d);
}

}  // namespace

TEST(Random, FillRespectsDistributionParameters) {
  InitSpec uniform;
  uniform.low = 2.0;
  uniform.high = 3.0;
  HostTensor u = make({1000}, uniform);
  fill_input(u, 5);
  for (const double v : u.logical_values()) EXPECT_TRUE(v >= 2.0 && v < 3.0);

  InitSpec constant;
  constant.kind = InitKind::Constant;
  constant.value = 0.25;
  HostTensor c = make({3, 3}, constant);
  fill_input(c, 5);
  for (const double v : c.logical_values()) EXPECT_EQ(v, 0.25);

  InitSpec normal;
  normal.kind = InitKind::Normal;
  normal.mean = 10.0;
  normal.stddev = 2.0;
  HostTensor n = make({20000}, normal);
  fill_input(n, 5);
  double sum = 0.0;
  double sq = 0.0;
  for (const double v : n.logical_values()) {
    sum += v;
    sq += v * v;
  }
  const double mean = sum / 20000.0;
  const double sd = std::sqrt(sq / 20000.0 - mean * mean);
  EXPECT_LT(std::fabs(mean - 10.0), 0.1);
  EXPECT_LT(std::fabs(sd - 2.0), 0.1);
}

TEST(Random, FillIsLayoutIndependent) {
  InitSpec spec;
  HostTensor contiguous = make({3, 4}, spec, "x");
  TensorDescriptor d = contiguous.descriptor();
  d.layout = Layout::Strided;
  d.strides = {1, 3};
  HostTensor strided(d);
  fill_input(contiguous, 11);
  fill_input(strided, 11);
  EXPECT_EQ(contiguous.logical_values(), strided.logical_values());
}
