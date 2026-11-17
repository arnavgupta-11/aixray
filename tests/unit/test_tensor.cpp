#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "aixray/tensor.hpp"

using namespace aixray;
using Dims = std::vector<std::int64_t>;

TEST(Tensor, DTypeNamesRoundTrip) {
  for (const auto name : dtype_names()) {
    auto dtype = parse_dtype(name);
    ASSERT_TRUE(dtype.has_value());
    EXPECT_EQ(to_string(*dtype), name);
  }
  EXPECT_FALSE(parse_dtype("float32").has_value());
  EXPECT_EQ(element_size(DType::F32), 4u);
  EXPECT_EQ(element_size(DType::BF16), 2u);
  EXPECT_EQ(element_size(DType::I64), 8u);
}

TEST(Tensor, DTypeAliasesAreHintsOnly) {
  EXPECT_EQ(dtype_from_alias("float32"), std::optional<DType>(DType::F32));
  EXPECT_EQ(dtype_from_alias("FP16"), std::optional<DType>(DType::F16));
  EXPECT_EQ(dtype_from_alias("double"), std::optional<DType>(DType::F64));
  EXPECT_FALSE(dtype_from_alias("complex64").has_value());
}

TEST(Tensor, RowMajorStrides) {
  EXPECT_EQ(row_major_strides(Dims{2, 3, 4}), (Dims{12, 4, 1}));
  EXPECT_EQ(row_major_strides(Dims{7}), (Dims{1}));
}

TEST(Tensor, ElementCountDetectsOverflow) {
  EXPECT_EQ(checked_element_count(Dims{2, 3, 4}), std::optional<std::int64_t>(24));
  const std::int64_t big = std::int64_t{1} << 32;
  EXPECT_FALSE(checked_element_count(Dims{big, big}).has_value());
  EXPECT_FALSE(checked_element_count(Dims{-1, 2}).has_value());
}

TEST(Tensor, StorageExtent) {
  EXPECT_EQ(checked_storage_extent(Dims{4, 8}, Dims{8, 1}), std::optional<std::int64_t>(32));
  // Transposed view of a 4x8 buffer.
  EXPECT_EQ(checked_storage_extent(Dims{8, 4}, Dims{1, 8}), std::optional<std::int64_t>(32));
  // Padded rows: 4 rows of 8 with a row pitch of 10.
  EXPECT_EQ(checked_storage_extent(Dims{4, 8}, Dims{10, 1}), std::optional<std::int64_t>(38));
  const std::int64_t max = std::numeric_limits<std::int64_t>::max();
  EXPECT_FALSE(checked_storage_extent(Dims{3}, Dims{max}).has_value());
}

TEST(Tensor, RowMajorDetectionIgnoresUnitDimensions) {
  EXPECT_TRUE(is_row_major(Dims{2, 3}, Dims{3, 1}));
  EXPECT_FALSE(is_row_major(Dims{2, 3}, Dims{1, 2}));
  EXPECT_TRUE(is_row_major(Dims{1, 3}, Dims{99, 1}));
  EXPECT_FALSE(is_row_major(Dims{2, 3}, Dims{3}));
}

TEST(Tensor, OverlapCheck) {
  EXPECT_TRUE(provably_non_overlapping(Dims{4, 8}, Dims{8, 1}));
  EXPECT_TRUE(provably_non_overlapping(Dims{8, 4}, Dims{1, 8}));    // transpose
  EXPECT_TRUE(provably_non_overlapping(Dims{4, 8}, Dims{10, 1}));   // padded
  EXPECT_FALSE(provably_non_overlapping(Dims{2, 2}, Dims{1, 1}));   // (0,1) and (1,0) alias
  EXPECT_FALSE(provably_non_overlapping(Dims{4, 8}, Dims{4, 1}));   // rows overlap
  EXPECT_TRUE(provably_non_overlapping(Dims{1, 5}, Dims{1, 1}));    // unit dim ignored
}

TEST(Tensor, FormatShape) {
  EXPECT_EQ(format_shape(Dims{4, 8}), std::string("[4, 8]"));
  EXPECT_EQ(format_shape(Dims{}), std::string("[]"));
}
