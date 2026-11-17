#include "aixray/host_tensor.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace aixray {

HostTensor::HostTensor(TensorDescriptor descriptor) : desc_(std::move(descriptor)) {
  element_count_ = checked_element_count(desc_.shape).value_or(0);
  storage_elements_ = checked_storage_extent(desc_.shape, desc_.strides).value_or(0);
  const std::size_t bytes = std::max<std::size_t>(storage_bytes(), 1);
  storage_.reset(static_cast<std::byte*>(::operator new[](bytes, std::align_val_t{kHostAlignment})));
  std::memset(storage_.get(), 0, bytes);
}

HostTensor HostTensor::clone() const {
  HostTensor copy(desc_);
  if (storage_bytes() > 0) std::memcpy(copy.data(), data(), storage_bytes());
  return copy;
}

std::size_t HostTensor::storage_bytes() const {
  return static_cast<std::size_t>(storage_elements_) * element_size(desc_.dtype);
}

std::int64_t HostTensor::offset_of(std::span<const std::int64_t> index) const {
  std::int64_t offset = 0;
  for (std::size_t i = 0; i < index.size(); ++i) offset += index[i] * desc_.strides[i];
  return offset;
}

namespace {

template <typename T>
T read_as(const std::byte* base, std::int64_t offset) {
  T value;
  std::memcpy(&value, base + static_cast<std::size_t>(offset) * sizeof(T), sizeof(T));
  return value;
}

template <typename T>
void write_as(std::byte* base, std::int64_t offset, T value) {
  std::memcpy(base + static_cast<std::size_t>(offset) * sizeof(T), &value, sizeof(T));
}

[[noreturn]] void unsupported(DType dtype) {
  throw std::logic_error("host element access is not implemented for dtype " + std::string(to_string(dtype)));
}

}  // namespace

double HostTensor::load(std::int64_t offset) const {
  const std::byte* base = data();
  switch (desc_.dtype) {
    case DType::F32: return static_cast<double>(read_as<float>(base, offset));
    case DType::F64: return read_as<double>(base, offset);
    case DType::I8: return static_cast<double>(read_as<std::int8_t>(base, offset));
    case DType::I32: return static_cast<double>(read_as<std::int32_t>(base, offset));
    case DType::I64: return static_cast<double>(read_as<std::int64_t>(base, offset));
    case DType::Bool: return read_as<std::uint8_t>(base, offset) != 0 ? 1.0 : 0.0;
    case DType::F16:
    case DType::BF16: unsupported(desc_.dtype);
  }
  unsupported(desc_.dtype);
}

void HostTensor::store(std::int64_t offset, double value) {
  std::byte* base = data();
  switch (desc_.dtype) {
    case DType::F32: write_as<float>(base, offset, static_cast<float>(value)); return;
    case DType::F64: write_as<double>(base, offset, value); return;
    case DType::I8: write_as<std::int8_t>(base, offset, static_cast<std::int8_t>(value)); return;
    case DType::I32: write_as<std::int32_t>(base, offset, static_cast<std::int32_t>(value)); return;
    case DType::I64: write_as<std::int64_t>(base, offset, static_cast<std::int64_t>(value)); return;
    case DType::Bool: write_as<std::uint8_t>(base, offset, value != 0.0 ? 1 : 0); return;
    case DType::F16:
    case DType::BF16: unsupported(desc_.dtype);
  }
}

std::vector<double> HostTensor::logical_values() const {
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(element_count_));
  for_each_index(desc_.shape, [&](std::span<const std::int64_t> index) { values.push_back(load(offset_of(index))); });
  return values;
}

void HostTensor::set_logical_values(std::span<const double> values) {
  if (values.size() != static_cast<std::size_t>(element_count_)) {
    throw std::invalid_argument("set_logical_values: expected " + std::to_string(element_count_) + " values, got " +
                                std::to_string(values.size()));
  }
  std::size_t k = 0;
  for_each_index(desc_.shape, [&](std::span<const std::int64_t> index) { store(offset_of(index), values[k++]); });
}

}  // namespace aixray
