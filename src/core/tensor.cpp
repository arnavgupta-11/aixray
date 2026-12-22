#include "aixray/tensor.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <utility>

namespace aixray {

namespace {

constexpr std::array<std::string_view, 8> kDTypeNames{"f16", "bf16", "f32", "f64", "i8", "i32", "i64", "bool"};
constexpr std::array<std::size_t, 8> kDTypeSizes{2, 2, 4, 8, 1, 4, 8, 1};
constexpr std::array<std::string_view, 2> kLayoutNames{"contiguous", "strided"};

constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

bool mul_overflows(std::int64_t a, std::int64_t b, std::int64_t& out) { return __builtin_mul_overflow(a, b, &out); }

}  // namespace

std::optional<DType> parse_dtype(std::string_view name) {
  for (std::size_t i = 0; i < kDTypeNames.size(); ++i) {
    if (kDTypeNames[i] == name) return static_cast<DType>(i);
  }
  return std::nullopt;
}

std::optional<DType> dtype_from_alias(std::string_view name) {
  static constexpr std::array<std::pair<std::string_view, DType>, 16> kAliases{{
      {"float16", DType::F16},
      {"fp16", DType::F16},
      {"half", DType::F16},
      {"bfloat16", DType::BF16},
      {"float32", DType::F32},
      {"fp32", DType::F32},
      {"float", DType::F32},
      {"float64", DType::F64},
      {"fp64", DType::F64},
      {"double", DType::F64},
      {"int8", DType::I8},
      {"int32", DType::I32},
      {"int", DType::I32},
      {"int64", DType::I64},
      {"long", DType::I64},
      {"boolean", DType::Bool},
  }};
  std::string lowered(name);
  for (char& c : lowered) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (auto exact = parse_dtype(lowered)) return exact;
  for (const auto& [alias, dtype] : kAliases) {
    if (alias == lowered) return dtype;
  }
  return std::nullopt;
}

std::string_view to_string(DType dtype) { return kDTypeNames[static_cast<std::size_t>(dtype)]; }

std::size_t element_size(DType dtype) { return kDTypeSizes[static_cast<std::size_t>(dtype)]; }

std::span<const std::string_view> dtype_names() { return kDTypeNames; }

std::optional<Layout> parse_layout(std::string_view name) {
  for (std::size_t i = 0; i < kLayoutNames.size(); ++i) {
    if (kLayoutNames[i] == name) return static_cast<Layout>(i);
  }
  return std::nullopt;
}

std::string_view to_string(Layout layout) { return kLayoutNames[static_cast<std::size_t>(layout)]; }

std::span<const std::string_view> layout_names() { return kLayoutNames; }

std::vector<std::int64_t> row_major_strides(std::span<const std::int64_t> shape) {
  std::vector<std::int64_t> strides(shape.size(), 1);
  std::int64_t running = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = running;
    running *= shape[i];
  }
  return strides;
}

std::optional<std::int64_t> checked_element_count(std::span<const std::int64_t> shape) {
  std::int64_t count = 1;
  for (const std::int64_t dim : shape) {
    if (dim < 0) return std::nullopt;
    if (mul_overflows(count, dim, count)) return std::nullopt;
  }
  return count;
}

std::optional<std::int64_t> checked_storage_extent(std::span<const std::int64_t> shape,
                                                   std::span<const std::int64_t> strides) {
  if (shape.size() != strides.size()) return std::nullopt;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] < 0 || strides[i] < 0) return std::nullopt;
    if (shape[i] == 0) return 0;
  }
  std::int64_t max_offset = 0;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    std::int64_t term = 0;
    if (mul_overflows(shape[i] - 1, strides[i], term)) return std::nullopt;
    if (max_offset > kInt64Max - term) return std::nullopt;
    max_offset += term;
  }
  if (max_offset == kInt64Max) return std::nullopt;
  return max_offset + 1;
}

bool is_row_major(std::span<const std::int64_t> shape, std::span<const std::int64_t> strides) {
  if (shape.size() != strides.size()) return false;
  std::int64_t expected = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    if (shape[i] != 1 && strides[i] != expected) return false;
    if (mul_overflows(expected, shape[i], expected)) return false;
  }
  return true;
}

bool provably_non_overlapping(std::span<const std::int64_t> shape, std::span<const std::int64_t> strides) {
  if (shape.size() != strides.size()) return false;
  std::vector<std::pair<std::int64_t, std::int64_t>> dims;  // (stride, size) for size > 1
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] > 1) dims.emplace_back(strides[i], shape[i]);
  }
  std::sort(dims.begin(), dims.end());
  std::int64_t min_stride = 1;
  for (const auto& [stride, size] : dims) {
    if (stride < min_stride) return false;
    if (mul_overflows(stride, size, min_stride)) min_stride = kInt64Max;
  }
  return true;
}

std::string_view to_string(InitKind kind) {
  switch (kind) {
    case InitKind::Uniform: return "uniform";
    case InitKind::Normal: return "normal";
    case InitKind::Constant: return "constant";
  }
  return "unknown";
}

std::string format_shape(std::span<const std::int64_t> dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(dims[i]);
  }
  out += ']';
  return out;
}

}  // namespace aixray
