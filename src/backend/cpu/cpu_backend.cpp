#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "aixray/backend.hpp"
#include "aixray/contract.hpp"
#include "aixray/cpu_kernels.hpp"

namespace aixray {

namespace cpu {

namespace {

using Strides = std::vector<std::int64_t>;

std::int64_t dot(std::span<const std::int64_t> index, const Strides& strides) {
  std::int64_t offset = 0;
  for (std::size_t i = 0; i < index.size(); ++i) offset += index[i] * strides[i];
  return offset;
}

// Strides that read `t` at the indices of a right-aligned broadcast shape of
// rank `rank`: broadcast dimensions get stride 0.
Strides broadcast_strides(const TensorDescriptor& t, std::size_t rank) {
  Strides s(rank, 0);
  const std::size_t shift = rank - t.rank();
  for (std::size_t i = 0; i < t.rank(); ++i) s[shift + i] = t.shape[i] == 1 ? 0 : t.strides[i];
  return s;
}

template <typename T, typename Op>
void elementwise_binary(const HostTensor& a, const HostTensor& b, HostTensor& out, Op op) {
  const TensorDescriptor& od = out.descriptor();
  const Strides sa = broadcast_strides(a.descriptor(), od.rank());
  const Strides sb = broadcast_strides(b.descriptor(), od.rank());
  const T* pa = a.typed<T>();
  const T* pb = b.typed<T>();
  T* po = out.typed<T>();
  for_each_index(od.shape, [&](std::span<const std::int64_t> idx) {
    po[dot(idx, od.strides)] = op(pa[dot(idx, sa)], pb[dot(idx, sb)]);
  });
}

template <typename T>
void relu(const HostTensor& x, HostTensor& out) {
  const T* px = x.typed<T>();
  T* po = out.typed<T>();
  const Strides& sx = x.descriptor().strides;
  const Strides& so = out.descriptor().strides;
  for_each_index(x.descriptor().shape, [&](std::span<const std::int64_t> idx) {
    const T v = px[dot(idx, sx)];
    po[dot(idx, so)] = (v > T(0) || std::isnan(v)) ? v : T(0);
  });
}

template <typename T>
void matmul(const HostTensor& a, const HostTensor& b, HostTensor& out) {
  const auto& ad = a.descriptor();
  const auto& bd = b.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t m = ad.shape[0];
  const std::int64_t k_dim = ad.shape[1];
  const std::int64_t n = bd.shape[1];
  const T* pa = a.typed<T>();
  const T* pb = b.typed<T>();
  T* po = out.typed<T>();
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::int64_t k = 0; k < k_dim; ++k) {
        acc += static_cast<double>(pa[i * ad.strides[0] + k * ad.strides[1]]) *
               static_cast<double>(pb[k * bd.strides[0] + j * bd.strides[1]]);
      }
      po[i * od.strides[0] + j * od.strides[1]] = static_cast<T>(acc);
    }
  }
}

// Calls fn(x_base, out_base) for every 1-D slice of `x` along `axis`.
template <typename F>
void for_each_slice(const TensorDescriptor& xd, const TensorDescriptor& od, std::size_t axis, F&& fn) {
  std::vector<std::int64_t> outer = xd.shape;
  outer[axis] = 1;
  for_each_index(outer, [&](std::span<const std::int64_t> idx) { fn(dot(idx, xd.strides), dot(idx, od.strides)); });
}

template <typename T>
void softmax(const HostTensor& x, HostTensor& out, std::size_t axis) {
  const auto& xd = x.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t n = xd.shape[axis];
  const std::int64_t xs = xd.strides[axis];
  const std::int64_t os = od.strides[axis];
  const T* px = x.typed<T>();
  T* po = out.typed<T>();
  for_each_slice(xd, od, axis, [&](std::int64_t xb, std::int64_t ob) {
    double max = -std::numeric_limits<double>::infinity();
    bool has_nan = false;
    for (std::int64_t k = 0; k < n; ++k) {
      const double v = static_cast<double>(px[xb + k * xs]);
      if (std::isnan(v)) has_nan = true;
      max = std::max(max, v);
    }
    if (has_nan) {
      for (std::int64_t k = 0; k < n; ++k) po[ob + k * os] = std::numeric_limits<T>::quiet_NaN();
      return;
    }
    // max = +inf or -inf yields NaN through inf - inf, matching common frameworks.
    double sum = 0.0;
    for (std::int64_t k = 0; k < n; ++k) sum += std::exp(static_cast<double>(px[xb + k * xs]) - max);
    for (std::int64_t k = 0; k < n; ++k) {
      po[ob + k * os] = static_cast<T>(std::exp(static_cast<double>(px[xb + k * xs]) - max) / sum);
    }
  });
}

template <typename T>
void layer_norm(const HostTensor& x, const HostTensor* gamma, const HostTensor* beta, HostTensor& out,
                std::size_t axis, double epsilon) {
  const auto& xd = x.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t n = xd.shape[axis];
  const std::int64_t xs = xd.strides[axis];
  const std::int64_t os = od.strides[axis];
  const T* px = x.typed<T>();
  T* po = out.typed<T>();
  const T* pg = gamma != nullptr ? gamma->typed<T>() : nullptr;
  const T* pbeta = beta != nullptr ? beta->typed<T>() : nullptr;
  const std::int64_t gs = gamma != nullptr ? gamma->descriptor().strides[0] : 0;
  const std::int64_t bs = beta != nullptr ? beta->descriptor().strides[0] : 0;
  const auto count = static_cast<double>(n);

  for_each_slice(xd, od, axis, [&](std::int64_t xb, std::int64_t ob) {
    double mean = 0.0;
    for (std::int64_t k = 0; k < n; ++k) mean += static_cast<double>(px[xb + k * xs]);
    mean /= count;
    double var = 0.0;
    for (std::int64_t k = 0; k < n; ++k) {
      const double d = static_cast<double>(px[xb + k * xs]) - mean;
      var += d * d;
    }
    var /= count;  // population variance, as in common LayerNorm implementations
    const double inv_std = 1.0 / std::sqrt(var + epsilon);
    for (std::int64_t k = 0; k < n; ++k) {
      double y = (static_cast<double>(px[xb + k * xs]) - mean) * inv_std;
      if (pg != nullptr) y = y * static_cast<double>(pg[k * gs]) + static_cast<double>(pbeta[k * bs]);
      po[ob + k * os] = static_cast<T>(y);
    }
  });
}

template <typename T>
void run_typed(const Operation& op, const std::vector<const HostTensor*>& in, HostTensor& out) {
  switch (op.type) {
    case OpType::Add:
      elementwise_binary<T>(*in[0], *in[1], out, [](T a, T b) { return static_cast<T>(a + b); });
      return;
    case OpType::Multiply:
      elementwise_binary<T>(*in[0], *in[1], out, [](T a, T b) { return static_cast<T>(a * b); });
      return;
    case OpType::MatMul:
      matmul<T>(*in[0], *in[1], out);
      return;
    case OpType::ReLU:
      relu<T>(*in[0], out);
      return;
    case OpType::Softmax:
      softmax<T>(*in[0], out, normalize_axis(op.attributes.axis, in[0]->descriptor().rank()));
      return;
    case OpType::LayerNorm:
      layer_norm<T>(*in[0], in.size() == 3 ? in[1] : nullptr, in.size() == 3 ? in[2] : nullptr, out,
                    normalize_axis(op.attributes.axis, in[0]->descriptor().rank()), op.attributes.epsilon);
      return;
  }
}

}  // namespace

void run_operation(const Operation& op, const std::vector<const HostTensor*>& inputs, HostTensor& output) {
  switch (output.descriptor().dtype) {
    case DType::F32: run_typed<float>(op, inputs, output); return;
    case DType::F64: run_typed<double>(op, inputs, output); return;
    default:
      throw std::invalid_argument("CPU reference kernels do not implement dtype " +
                                  std::string(to_string(output.descriptor().dtype)));
  }
}

}  // namespace cpu

namespace {

class CpuBackend final : public Backend {
 public:
  CpuBackend() {
    caps_.name = "cpu";
    caps_.kind = "reference";
    caps_.description = "Single-threaded reference kernels; double accumulation; any strided layout";
    for (const auto name : op_type_names()) {
      caps_.operations.emplace_back(*parse_op_type(name), std::vector<DType>{DType::F32, DType::F64});
    }
    caps_.strided_tensors = true;
    caps_.max_rank = kMaxRank;
    caps_.max_tensor_bytes = std::int64_t{2} << 30;  // 2 GiB
    caps_.max_total_bytes = std::int64_t{8} << 30;   // 8 GiB
    caps_.deterministic = true;
  }

  const BackendCapabilities& capabilities() const override { return caps_; }

  ExecutionStatus execute(const Workload& w, std::vector<HostTensor>& tensors) override {
    std::unordered_map<std::string_view, std::size_t> index;
    for (std::size_t i = 0; i < w.tensors.size(); ++i) index.emplace(w.tensors[i].id, i);

    for (const std::size_t op_index : w.execution_order) {
      const Operation& op = w.operations[op_index];
      try {
        std::vector<const HostTensor*> inputs;
        for (const auto& id : op.inputs) inputs.push_back(&tensors.at(index.at(id)));
        cpu::run_operation(op, inputs, tensors.at(index.at(op.outputs.front())));
      } catch (const std::exception& e) {
        return ExecutionStatus::failure(e.what(), op.id);
      }
    }
    return ExecutionStatus::success();
  }

 private:
  BackendCapabilities caps_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace aixray
