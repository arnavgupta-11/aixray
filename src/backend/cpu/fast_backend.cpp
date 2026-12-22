// "cpu-fast": a CPU candidate backend written the way an optimized kernel
// library often is: loops ordered for the cache, and arithmetic in the tensor
// dtype instead of double. Its results differ from the reference by rounding,
// which is exactly what differential testing is designed to tolerate (or
// catch, when the error grows).

#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "aixray/backend.hpp"
#include "aixray/contract.hpp"
#include "aixray/cpu_kernels.hpp"

namespace aixray {

namespace {

template <typename T>
void matmul_fast(const HostTensor& a, const HostTensor& b, HostTensor& out) {
  const auto& ad = a.descriptor();
  const auto& bd = b.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t m = ad.shape[0], kd = ad.shape[1], n = bd.shape[1];
  const T* pa = a.typed<T>();
  const T* pb = b.typed<T>();
  T* po = out.typed<T>();
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) po[i * od.strides[0] + j * od.strides[1]] = T(0);
    // i-k-j order: the inner loop walks a row of B and a row of the output.
    for (std::int64_t k = 0; k < kd; ++k) {
      const T aik = pa[i * ad.strides[0] + k * ad.strides[1]];
      for (std::int64_t j = 0; j < n; ++j) {
        po[i * od.strides[0] + j * od.strides[1]] += aik * pb[k * bd.strides[0] + j * bd.strides[1]];
      }
    }
  }
}

template <typename F>
void slices(const TensorDescriptor& xd, const TensorDescriptor& od, std::size_t axis, F&& fn) {
  std::vector<std::int64_t> outer = xd.shape;
  outer[axis] = 1;
  for_each_index(outer, [&](std::span<const std::int64_t> idx) {
    std::int64_t xb = 0, ob = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
      xb += idx[i] * xd.strides[i];
      ob += idx[i] * od.strides[i];
    }
    fn(xb, ob);
  });
}

template <typename T>
void softmax_fast(const HostTensor& x, HostTensor& out, std::size_t axis) {
  const auto& xd = x.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t n = xd.shape[axis], xs = xd.strides[axis], os = od.strides[axis];
  const T* px = x.typed<T>();
  T* po = out.typed<T>();
  slices(xd, od, axis, [&](std::int64_t xb, std::int64_t ob) {
    T max = -std::numeric_limits<T>::infinity();
    for (std::int64_t k = 0; k < n; ++k)
      max = std::isnan(px[xb + k * xs]) ? px[xb + k * xs] : std::max(max, px[xb + k * xs]);
    T sum = 0;
    for (std::int64_t k = 0; k < n; ++k) {
      const T e = std::exp(px[xb + k * xs] - max);
      po[ob + k * os] = e;
      sum += e;
    }
    const T inv = T(1) / sum;
    for (std::int64_t k = 0; k < n; ++k) po[ob + k * os] *= inv;
  });
}

template <typename T>
void layernorm_fast(const HostTensor& x, const HostTensor* gamma, const HostTensor* beta, HostTensor& out,
                    std::size_t axis, double epsilon) {
  const auto& xd = x.descriptor();
  const auto& od = out.descriptor();
  const std::int64_t n = xd.shape[axis], xs = xd.strides[axis], os = od.strides[axis];
  const T* px = x.typed<T>();
  T* po = out.typed<T>();
  const T* pg = gamma ? gamma->typed<T>() : nullptr;
  const T* pb = beta ? beta->typed<T>() : nullptr;
  const std::int64_t gs = gamma ? gamma->descriptor().strides[0] : 0, bs = beta ? beta->descriptor().strides[0] : 0;
  slices(xd, od, axis, [&](std::int64_t xb, std::int64_t ob) {
    // One pass: var = E[x^2] - E[x]^2. Fast, but loses precision when the mean
    // is large compared with the spread (catastrophic cancellation).
    T sum = 0, sum_sq = 0;
    for (std::int64_t k = 0; k < n; ++k) {
      const T v = px[xb + k * xs];
      sum += v;
      sum_sq += v * v;
    }
    const T mean = sum / static_cast<T>(n);
    const T var = std::max(T(0), sum_sq / static_cast<T>(n) - mean * mean);
    const T inv = T(1) / std::sqrt(var + static_cast<T>(epsilon));
    for (std::int64_t k = 0; k < n; ++k) {
      T y = (px[xb + k * xs] - mean) * inv;
      if (pg) y = y * pg[k * gs] + pb[k * bs];
      po[ob + k * os] = y;
    }
  });
}

template <typename T>
void run_fast(const Operation& op, const std::vector<const HostTensor*>& in, HostTensor& out) {
  const std::size_t rank = in[0]->descriptor().rank();
  switch (op.type) {
    case OpType::MatMul: matmul_fast<T>(*in[0], *in[1], out); return;
    case OpType::Softmax: softmax_fast<T>(*in[0], out, normalize_axis(op.attributes.axis, rank)); return;
    case OpType::LayerNorm:
      layernorm_fast<T>(*in[0], in.size() == 3 ? in[1] : nullptr, in.size() == 3 ? in[2] : nullptr, out,
                        normalize_axis(op.attributes.axis, rank), op.attributes.epsilon);
      return;
    case OpType::Add:
    case OpType::Multiply:
    case OpType::ReLU:
      cpu::run_operation(op, in, out);  // elementwise: identical in any precision order
      return;
  }
}

class CpuFastBackend final : public Backend {
 public:
  CpuFastBackend() {
    caps_.name = "cpu-fast";
    caps_.kind = "candidate";
    caps_.description = "Optimized CPU candidate: cache-friendly loops, accumulation in the tensor dtype";
    for (const auto name : op_type_names()) {
      caps_.operations.emplace_back(*parse_op_type(name), std::vector<DType>{DType::F32, DType::F64});
    }
    caps_.max_tensor_bytes = std::int64_t{2} << 30;
    caps_.max_total_bytes = std::int64_t{8} << 30;
  }

  const BackendCapabilities& capabilities() const override { return caps_; }

  ExecutionStatus execute(const Workload& w, std::vector<HostTensor>& tensors) override {
    std::unordered_map<std::string_view, std::size_t> index;
    for (std::size_t i = 0; i < w.tensors.size(); ++i) index.emplace(w.tensors[i].id, i);
    for (const std::size_t op_index : w.execution_order) {
      const Operation& op = w.operations[op_index];
      try {
        std::vector<const HostTensor*> in;
        for (const auto& id : op.inputs) in.push_back(&tensors.at(index.at(id)));
        HostTensor& out = tensors.at(index.at(op.outputs.front()));
        switch (out.descriptor().dtype) {
          case DType::F32: run_fast<float>(op, in, out); break;
          case DType::F64: run_fast<double>(op, in, out); break;
          default: throw std::invalid_argument("cpu-fast does not implement this dtype");
        }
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

std::unique_ptr<Backend> make_cpu_fast_backend() { return std::make_unique<CpuFastBackend>(); }

}  // namespace aixray
