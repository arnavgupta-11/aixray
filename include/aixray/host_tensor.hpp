// Tensor values in host (CPU) memory.
//
// A HostTensor owns 64-byte-aligned storage large enough for every element
// its strides can reach. Elements are addressed by storage offset (in
// elements); `logical` helpers walk the tensor in row-major index order,
// independent of its layout.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <vector>

#include "aixray/tensor.hpp"

namespace aixray {

inline constexpr std::size_t kHostAlignment = 64;

class HostTensor {
 public:
  HostTensor() = default;
  // Allocates zero-initialized storage. Precondition: the descriptor passed
  // manifest validation (sizes fit in 64 bits).
  explicit HostTensor(TensorDescriptor descriptor);

  HostTensor(HostTensor&&) noexcept = default;
  HostTensor& operator=(HostTensor&&) noexcept = default;
  HostTensor(const HostTensor&) = delete;
  HostTensor& operator=(const HostTensor&) = delete;

  HostTensor clone() const;

  const TensorDescriptor& descriptor() const { return desc_; }
  std::int64_t element_count() const { return element_count_; }
  std::int64_t storage_elements() const { return storage_elements_; }
  std::size_t storage_bytes() const;

  std::byte* data() { return storage_.get(); }
  const std::byte* data() const { return storage_.get(); }

  template <typename T>
  T* typed() {
    return reinterpret_cast<T*>(storage_.get());
  }
  template <typename T>
  const T* typed() const {
    return reinterpret_cast<const T*>(storage_.get());
  }

  // Storage offset (in elements) of a multi-index.
  std::int64_t offset_of(std::span<const std::int64_t> index) const;

  // Element value converted to/from double. Supported for f32, f64, i8, i32,
  // i64 and bool; throws std::logic_error for f16/bf16.
  double load(std::int64_t storage_offset) const;
  void store(std::int64_t storage_offset, double value);

  // All elements in row-major index order.
  std::vector<double> logical_values() const;
  void set_logical_values(std::span<const double> values);

 private:
  struct AlignedDelete {
    void operator()(std::byte* p) const { ::operator delete[](p, std::align_val_t{kHostAlignment}); }
  };

  TensorDescriptor desc_;
  std::int64_t element_count_ = 0;
  std::int64_t storage_elements_ = 0;
  std::unique_ptr<std::byte[], AlignedDelete> storage_;
};

// Calls fn(index) for every multi-index of `shape` in row-major order.
// `index` is a reused buffer; copy it if you need to keep it.
template <typename F>
void for_each_index(std::span<const std::int64_t> shape, F&& fn) {
  for (const std::int64_t d : shape) {
    if (d <= 0) return;
  }
  std::vector<std::int64_t> index(shape.size(), 0);
  while (true) {
    fn(std::span<const std::int64_t>(index));
    std::size_t k = shape.size();
    while (k > 0) {
      --k;
      if (++index[k] < shape[k]) break;
      index[k] = 0;
      if (k == 0) return;
    }
    if (shape.empty()) return;
  }
}

}  // namespace aixray
