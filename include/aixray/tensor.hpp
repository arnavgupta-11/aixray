// Tensor descriptors: shape, element type, layout and strides.
//
// Strides are measured in elements (not bytes) and every descriptor that
// leaves the manifest parser has them populated, even for contiguous tensors.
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

enum class DType { F16, BF16, F32, F64, I8, I32, I64, Bool };

std::optional<DType> parse_dtype(std::string_view name);
// Maps common spellings such as "float32" or "fp16" to the canonical dtype,
// for "did you mean" hints. Never used to accept a manifest.
std::optional<DType> dtype_from_alias(std::string_view name);
std::string_view to_string(DType dtype);
std::size_t element_size(DType dtype);  // bytes per element
std::span<const std::string_view> dtype_names();

enum class Layout { Contiguous, Strided };

std::optional<Layout> parse_layout(std::string_view name);
std::string_view to_string(Layout layout);
std::span<const std::string_view> layout_names();

inline constexpr std::size_t kMaxRank = 8;

// Row-major (C-order) strides. Precondition: the element count fits in int64.
std::vector<std::int64_t> row_major_strides(std::span<const std::int64_t> shape);

// Product of dimensions, or nullopt on overflow or a negative dimension.
std::optional<std::int64_t> checked_element_count(std::span<const std::int64_t> shape);

// Number of elements of backing storage the view can reach
// (largest reachable offset + 1), or nullopt on overflow or negative input.
std::optional<std::int64_t> checked_storage_extent(std::span<const std::int64_t> shape,
                                                   std::span<const std::int64_t> strides);

// True if `strides` are the row-major strides for `shape`. Strides of
// dimensions with size 1 are ignored, because they never affect addressing.
bool is_row_major(std::span<const std::int64_t> shape, std::span<const std::int64_t> strides);

// True if no two distinct indices can map to the same element. This is a
// sufficient check (sorted-stride test), so `false` means "may overlap".
bool provably_non_overlapping(std::span<const std::int64_t> shape,
                              std::span<const std::int64_t> strides);

// How a graph input is filled with values. Values are generated in logical
// row-major order, so the same tensor with a different layout gets the same
// logical values.
enum class InitKind { Uniform, Normal, Constant };

std::string_view to_string(InitKind kind);

struct InitSpec {
  InitKind kind = InitKind::Uniform;
  double low = -1.0;   // uniform: [low, high)
  double high = 1.0;
  double mean = 0.0;   // normal
  double stddev = 1.0;
  double value = 0.0;  // constant
};

struct TensorDescriptor {
  std::string id;
  std::vector<std::int64_t> shape;
  DType dtype = DType::F32;
  Layout layout = Layout::Contiguous;
  std::vector<std::int64_t> strides;
  InitSpec init;              // used only when the tensor is a graph input
  bool init_declared = false;
  json::SourcePos source;     // position of the tensor object in the manifest

  std::size_t rank() const { return shape.size(); }
};

// "[4, 8]"
std::string format_shape(std::span<const std::int64_t> dims);

}  // namespace aixray
