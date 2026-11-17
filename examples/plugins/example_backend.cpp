// Example backend plugin. Build: it is built with AIXRay as
// aixray_example_plugin.so. Use:
//   aixray backends --plugin=build/dev/aixray_example_plugin.so
//   aixray compare examples/valid/matmul_relu.json --candidate=example --plugin=build/dev/aixray_example_plugin.so
//
// It implements matmul, add and relu for contiguous f32 tensors with plain
// loops, to show the minimum a backend needs: capabilities and execute().

#include <stdexcept>
#include <unordered_map>

#include "aixray/plugin.hpp"

namespace {

using namespace aixray;

class ExampleBackend final : public Backend {
 public:
  explicit ExampleBackend(const BackendOptions& options) {
    if (!options.empty()) throw std::invalid_argument("the example plugin takes no options");
    caps_.name = "example";
    caps_.kind = "plugin";
    caps_.description = "Example plugin: matmul, add, relu; f32; contiguous only";
    caps_.operations = {{OpType::MatMul, {DType::F32}}, {OpType::Add, {DType::F32}}, {OpType::ReLU, {DType::F32}}};
    caps_.strided_tensors = false;
    caps_.max_tensor_bytes = std::int64_t{256} << 20;
    caps_.max_total_bytes = std::int64_t{1} << 30;
  }

  const BackendCapabilities& capabilities() const override { return caps_; }

  ExecutionStatus execute(const Workload& w, std::vector<HostTensor>& tensors) override {
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < w.tensors.size(); ++i) index[w.tensors[i].id] = i;
    for (const std::size_t k : w.execution_order) {
      const Operation& op = w.operations[k];
      const HostTensor& a = tensors[index[op.inputs[0]]];
      HostTensor& out = tensors[index[op.outputs[0]]];
      const float* pa = a.typed<float>();
      float* po = out.typed<float>();
      const auto n = out.element_count();
      if (op.type == OpType::ReLU) {
        for (std::int64_t i = 0; i < n; ++i) po[i] = pa[i] > 0.0f ? pa[i] : 0.0f;
      } else if (op.type == OpType::Add) {
        const HostTensor& b = tensors[index[op.inputs[1]]];
        if (a.element_count() != n || b.element_count() != n) {
          return ExecutionStatus::failure("example plugin: add does not broadcast", op.id);
        }
        const float* pb = b.typed<float>();
        for (std::int64_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
      } else if (op.type == OpType::MatMul) {
        const HostTensor& b = tensors[index[op.inputs[1]]];
        const float* pb = b.typed<float>();
        const auto m = a.descriptor().shape[0], kk = a.descriptor().shape[1], nn = b.descriptor().shape[1];
        for (std::int64_t i = 0; i < m; ++i) {
          for (std::int64_t j = 0; j < nn; ++j) {
            float acc = 0.0f;
            for (std::int64_t x = 0; x < kk; ++x) acc += pa[i * kk + x] * pb[x * nn + j];
            po[i * nn + j] = acc;
          }
        }
      } else {
        return ExecutionStatus::failure("example plugin: unsupported operation", op.id);
      }
    }
    return ExecutionStatus::success();
  }

 private:
  BackendCapabilities caps_;
};

}  // namespace

AIXRAY_PLUGIN_EXPORT int aixray_plugin_abi_version() { return aixray::kPluginAbiVersion; }
AIXRAY_PLUGIN_EXPORT const char* aixray_plugin_name() { return "example"; }
AIXRAY_PLUGIN_EXPORT aixray::Backend* aixray_plugin_create(const aixray::BackendOptions* options) {
  return new ExampleBackend(*options);
}
AIXRAY_PLUGIN_EXPORT void aixray_plugin_destroy(aixray::Backend* backend) { delete backend; }
