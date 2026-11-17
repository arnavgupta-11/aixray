#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>

#include "aixray/backend.hpp"
#include "aixray/execution.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest.hpp"
#include "aixray/run_report.hpp"

using namespace aixray;

namespace {

Workload load(const std::string& example) {
  auto r = load_manifest(std::filesystem::path(AIXRAY_SOURCE_DIR) / "examples" / "valid" / example);
  if (!r.ok()) throw std::runtime_error("example does not parse: " + example);
  return std::move(*r.workload);
}

Workload parse(const std::string& text) {
  auto r = parse_manifest(text);
  if (!r.ok()) throw std::runtime_error("test manifest does not parse: " + r.diagnostics.front().message);
  return std::move(*r.workload);
}

bool has(const std::vector<Diagnostic>& ds, const std::string& code) {
  for (const auto& d : ds) {
    if (d.code == code) return true;
  }
  return false;
}

// A backend with configurable capabilities that fails if it is ever asked to
// execute, for testing capability checks.
class LimitedBackend final : public Backend {
 public:
  explicit LimitedBackend(BackendCapabilities caps) : caps_(std::move(caps)) {}
  const BackendCapabilities& capabilities() const override { return caps_; }
  ExecutionStatus execute(const Workload&, std::vector<HostTensor>&) override {
    ++calls;
    return ExecutionStatus::failure("injected failure", "op2");
  }
  int calls = 0;

 private:
  BackendCapabilities caps_;
};

BackendCapabilities limited_caps() {
  BackendCapabilities c;
  c.name = "limited";
  c.kind = "mock";
  c.operations = {{OpType::MatMul, {DType::F32}}, {OpType::ReLU, {DType::F32}}};
  c.strided_tensors = false;
  return c;
}

}  // namespace

TEST(Execution, RunsExamplesOnCpu) {
  for (const char* name : {"matmul_relu.json", "mlp_block.json", "residual_layernorm.json"}) {
    const Workload w = load(name);
    auto backend = make_cpu_backend();
    const RunResult r = run_workload(w, *backend);
    EXPECT_TRUE(r.ok());
    EXPECT_TRUE(r.executed);
    EXPECT_EQ(r.tensors.size(), w.tensors.size());
    EXPECT_EQ(r.backend, std::string("cpu"));
  }
}

TEST(Execution, ReproducibleChecksums) {
  const Workload w = load("mlp_block.json");
  auto backend = make_cpu_backend();
  const RunResult a = run_workload(w, *backend);
  const RunResult b = run_workload(w, *backend);
  ASSERT_TRUE(a.ok() && b.ok());
  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    EXPECT_EQ(compute_stats(a.tensors[i]).checksum, compute_stats(b.tensors[i]).checksum);
  }
}

TEST(Execution, DifferentSeedsGiveDifferentInputs) {
  Workload w = load("matmul_relu.json");
  auto backend = make_cpu_backend();
  const RunResult a = run_workload(w, *backend);
  w.seed += 1;
  const RunResult b = run_workload(w, *backend);
  EXPECT_NE(compute_stats(a.tensors[0]).checksum, compute_stats(b.tensors[0]).checksum);
}

TEST(Execution, ReluOutputIsNonNegative) {
  const Workload w = load("matmul_relu.json");
  auto backend = make_cpu_backend();
  const RunResult r = run_workload(w, *backend);
  ASSERT_TRUE(r.ok());
  for (const double v : r.tensors[3].logical_values()) EXPECT_TRUE(v >= 0.0);
}

TEST(Execution, RoleOf) {
  const Workload w = load("matmul_relu.json");
  EXPECT_TRUE(role_of(w, 0) == TensorRole::Input);
  EXPECT_TRUE(role_of(w, 2) == TensorRole::Intermediate);
  EXPECT_TRUE(role_of(w, 3) == TensorRole::Output);
}

TEST(Execution, CapabilityChecksStopBeforeExecution) {
  const Workload w = load("residual_layernorm.json");  // strided input, add + layernorm
  LimitedBackend backend(limited_caps());
  const RunResult r = run_workload(w, backend);
  EXPECT_FALSE(r.executed);
  EXPECT_EQ(backend.calls, 0);
  EXPECT_TRUE(has(r.diagnostics, "AXR-402"));  // add, layernorm not implemented
  EXPECT_TRUE(has(r.diagnostics, "AXR-404"));  // strided X
}

TEST(Execution, DTypeAndRequirementChecks) {
  const Workload w = parse(R"({"schema_version": "1.0", "name": "f", "seed": 1,
    "requirements": {"backends": ["cpu"]},
    "tensors": [{"id": "a", "shape": [2], "dtype": "f64"}, {"id": "b", "shape": [2], "dtype": "f64"}],
    "operations": [{"id": "r", "type": "relu", "inputs": ["a"], "outputs": ["b"]}]})");
  Diagnostics d;
  check_backend_support(w, limited_caps(), d);
  EXPECT_TRUE(has(d.items(), "AXR-403"));
  EXPECT_TRUE(has(d.items(), "AXR-405"));
}

TEST(Execution, MemoryLimit) {
  const Workload w = load("matmul_relu.json");
  BackendCapabilities caps = limited_caps();
  caps.max_tensor_bytes = 64;  // A is 4x8 f32 = 128 bytes
  Diagnostics d;
  check_backend_support(w, caps, d);
  EXPECT_TRUE(has(d.items(), "AXR-407"));
}

TEST(Execution, BackendFailureIsReportedWithOperation) {
  const Workload w = load("matmul_relu.json");
  LimitedBackend backend(limited_caps());
  const RunResult r = run_workload(w, backend);
  EXPECT_EQ(backend.calls, 1);
  EXPECT_FALSE(r.ok());
  ASSERT_TRUE(has(r.diagnostics, "AXR-406"));
  EXPECT_EQ(r.diagnostics.back().path, std::string("/operations/1"));
}

TEST(Execution, NonFiniteOutputWarns) {
  const Workload w = parse(R"({"schema_version": "1.0", "name": "inf", "seed": 1,
    "tensors": [{"id": "a", "shape": [2], "dtype": "f32", "init": {"distribution": "constant", "value": 3e38}},
                {"id": "b", "shape": [2], "dtype": "f32"}],
    "operations": [{"id": "m", "type": "add", "inputs": ["a", "a"], "outputs": ["b"]}]})");
  auto backend = make_cpu_backend();
  const RunResult r = run_workload(w, *backend);
  EXPECT_TRUE(r.ok());  // a warning, not an error
  EXPECT_TRUE(has(r.diagnostics, "AXR-408"));
  EXPECT_EQ(compute_stats(r.tensors[1]).inf_count, 2);
}

TEST(Execution, RunReportIsValidJson) {
  const Workload w = load("matmul_relu.json");
  auto backend = make_cpu_backend();
  const RunResult r = run_workload(w, *backend);
  const std::string text = run_report_json("m.json", &w, r, {true, true});
  auto parsed = json::parse(text);
  ASSERT_TRUE(parsed.value.has_value());
  EXPECT_EQ(parsed.value->find("format")->text, std::string(kRunFormat));
  EXPECT_EQ(parsed.value->find("status")->text, std::string("ok"));
  const auto& tensors = parsed.value->find("tensors")->items;
  ASSERT_EQ(tensors.size(), 4u);
  EXPECT_EQ(tensors[0].find("values")->items.size(), 32u);
  EXPECT_EQ(tensors[3].find("role")->text, std::string("output"));
  EXPECT_EQ(json_value(std::nan("")), std::string("\"NaN\""));
}

TEST(Execution, ValidateWorkloadFileCombinesPhases) {
  const auto dir = std::filesystem::path(AIXRAY_SOURCE_DIR) / "examples";
  auto cpu = make_cpu_backend();
  EXPECT_TRUE(validate_workload_file(dir / "valid" / "mlp_block.json", &cpu->capabilities()).ok());
  const auto contract = validate_workload_file(dir / "invalid" / "AXR-306_matmul_inner_dimension.json", nullptr);
  EXPECT_FALSE(contract.ok());
  EXPECT_TRUE(has(contract.diagnostics, "AXR-306"));
}
