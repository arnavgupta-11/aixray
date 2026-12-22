// "mock": a test backend with controlled fault injection.
//
// It runs the CPU reference kernels and then breaks the result in a chosen,
// deterministic way, so the diagnostic machinery (comparison, attribution,
// fuzzing, minimization, regression detection) can be tested end to end.
// It declares narrow capabilities (f32, contiguous only) to exercise
// capability checks. It says nothing about any real device.

#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "aixray/backend.hpp"
#include "aixray/cpu_kernels.hpp"

namespace aixray {

namespace {

enum class Fault { None, Perturb, NaN, RemainderBug, Fail, Delay, Nondeterministic };

Fault parse_fault(const std::string& name) {
  if (name == "none") return Fault::None;
  if (name == "perturb") return Fault::Perturb;
  if (name == "nan") return Fault::NaN;
  if (name == "remainder-bug") return Fault::RemainderBug;
  if (name == "fail") return Fault::Fail;
  if (name == "delay") return Fault::Delay;
  if (name == "nondeterministic") return Fault::Nondeterministic;
  throw std::invalid_argument("unknown fault '" + name +
                              "'; expected none, perturb, nan, remainder-bug, fail, delay or nondeterministic");
}

double parse_number(const std::string& key, const std::string& text) {
  try {
    std::size_t used = 0;
    const double v = std::stod(text, &used);
    if (used != text.size() || !(v >= 0)) throw std::invalid_argument(text);
    return v;
  } catch (const std::exception&) {
    throw std::invalid_argument("option '" + key + "' must be a non-negative number, got '" + text + "'");
  }
}

// Element in the middle of the tensor's logical order, as a storage offset.
std::int64_t middle_offset(const HostTensor& t) {
  std::int64_t target = t.element_count() / 2, k = 0, offset = 0;
  for_each_index(t.descriptor().shape, [&](std::span<const std::int64_t> idx) {
    if (k++ == target) offset = t.offset_of(idx);
  });
  return offset;
}

class MockBackend final : public Backend {
 public:
  explicit MockBackend(const BackendOptions& options) {
    for (const auto& [key, value] : options) {
      if (key == "inject") {
        fault_ = parse_fault(value);
        fault_name_ = value;
      } else if (key == "target") {
        target_ = value;
      } else if (key == "magnitude") {
        magnitude_ = parse_number(key, value);
      } else if (key == "delay_us") {
        delay_us_ = parse_number(key, value);
      } else {
        throw std::invalid_argument("mock backend has no option '" + key +
                                    "'; expected inject, target, magnitude or delay_us");
      }
    }
    caps_.name = "mock";
    caps_.kind = "mock";
    caps_.description = "Test backend: reference kernels plus injected fault '" + fault_name_ +
                        "'; f32 and contiguous tensors only; not a real device";
    for (const auto name : op_type_names())
      caps_.operations.emplace_back(*parse_op_type(name), std::vector<DType>{DType::F32});
    caps_.strided_tensors = false;
    caps_.max_tensor_bytes = std::int64_t{1} << 30;
    caps_.max_total_bytes = std::int64_t{4} << 30;
    caps_.deterministic = fault_ != Fault::Nondeterministic;
  }

  const BackendCapabilities& capabilities() const override { return caps_; }

  ExecutionStatus execute(const Workload& w, std::vector<HostTensor>& tensors) override {
    ++calls_;
    std::unordered_map<std::string_view, std::size_t> index;
    for (std::size_t i = 0; i < w.tensors.size(); ++i) index.emplace(w.tensors[i].id, i);
    const std::string target =
        target_.empty() && !w.execution_order.empty() ? w.operations[w.execution_order.front()].id : target_;

    for (const std::size_t op_index : w.execution_order) {
      const Operation& op = w.operations[op_index];
      const bool targeted = op.id == target;
      try {
        std::vector<const HostTensor*> in;
        for (const auto& id : op.inputs) in.push_back(&tensors.at(index.at(id)));
        HostTensor& out = tensors.at(index.at(op.outputs.front()));
        if (targeted && fault_ == Fault::Fail) return ExecutionStatus::failure("injected failure", op.id);
        cpu::run_operation(op, in, out);

        if (fault_ == Fault::RemainderBug && op.type == OpType::MatMul) remainder_bug(*in[0], *in[1], out);
        if (!targeted) continue;
        if (fault_ == Fault::Perturb || (fault_ == Fault::Nondeterministic && calls_ % 2 == 0)) {
          const std::int64_t at = middle_offset(out);
          const double v = out.load(at);
          out.store(at, v == 0.0 ? magnitude_ : v * (1.0 + magnitude_));
        } else if (fault_ == Fault::NaN) {
          out.store(middle_offset(out), std::numeric_limits<double>::quiet_NaN());
        } else if (fault_ == Fault::Delay) {
          std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long long>(delay_us_)));
        }
      } catch (const std::exception& e) {
        return ExecutionStatus::failure(e.what(), op.id);
      }
    }
    return ExecutionStatus::success();
  }

 private:
  // Simulates a vectorized kernel that mishandles the remainder loop: when K
  // is not a multiple of 4, the last product of every dot product is dropped.
  static void remainder_bug(const HostTensor& a, const HostTensor& b, HostTensor& out) {
    const auto& ad = a.descriptor();
    const auto& bd = b.descriptor();
    const auto& od = out.descriptor();
    const std::int64_t kd = ad.shape[1];
    if (kd % 4 == 0) return;
    const float* pa = a.typed<float>();
    const float* pb = b.typed<float>();
    float* po = out.typed<float>();
    for (std::int64_t i = 0; i < ad.shape[0]; ++i) {
      for (std::int64_t j = 0; j < bd.shape[1]; ++j) {
        po[i * od.strides[0] + j * od.strides[1]] -=
            pa[i * ad.strides[0] + (kd - 1) * ad.strides[1]] * pb[(kd - 1) * bd.strides[0] + j * bd.strides[1]];
      }
    }
  }

  BackendCapabilities caps_;
  Fault fault_ = Fault::None;
  std::string fault_name_ = "none";
  std::string target_;
  double magnitude_ = 1e-3;
  double delay_us_ = 1000;
  long long calls_ = 0;
};

}  // namespace

std::unique_ptr<Backend> make_mock_backend(const BackendOptions& options) {
  return std::make_unique<MockBackend>(options);
}

}  // namespace aixray
