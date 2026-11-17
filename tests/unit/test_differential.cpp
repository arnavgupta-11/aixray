#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

#include "aixray/backend.hpp"
#include "aixray/benchmark.hpp"
#include "aixray/comparison.hpp"
#include "aixray/fuzzing.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/report.hpp"
#include "aixray/run_report.hpp"

using namespace aixray;

namespace {

Workload load(const std::string& example) {
  auto r = load_manifest(std::filesystem::path(AIXRAY_SOURCE_DIR) / "examples" / "valid" / example);
  if (!r.ok()) throw std::runtime_error("example does not parse: " + example);
  return std::move(*r.workload);
}

bool has(const std::vector<Diagnostic>& ds, const std::string& code) {
  for (const auto& d : ds) {
    if (d.code == code) return true;
  }
  return false;
}

std::unique_ptr<Backend> mock(const std::string& fault, const std::string& target = "") {
  BackendOptions o{{"inject", fault}};
  if (!target.empty()) o["target"] = target;
  return make_mock_backend(o);
}

std::filesystem::path temp_file(const std::string& name) {
  return std::filesystem::temp_directory_path() / ("aixray_test_" + name);
}

}  // namespace

TEST(Comparison, ValuesMatchRules) {
  const Tolerance t{1e-5, 1e-4};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(values_match(1.0, 1.00005, t));
  EXPECT_FALSE(values_match(1.0, 1.001, t));
  EXPECT_TRUE(values_match(0.0, 5e-6, t));
  EXPECT_TRUE(values_match(nan, nan, t));
  EXPECT_FALSE(values_match(nan, 1.0, t));
  EXPECT_TRUE(values_match(inf, inf, t));
  EXPECT_FALSE(values_match(inf, -inf, t));
}

TEST(Comparison, CpuFastMatchesReferenceOnExamples) {
  for (const char* name : {"matmul_relu.json", "mlp_block.json", "residual_layernorm.json"}) {
    Workload w = load(name);
    w.required_backends.clear();
    auto ref = make_cpu_backend();
    auto fast = make_cpu_fast_backend();
    const ComparisonResult r = compare_backends(w, *ref, *fast, {});
    EXPECT_TRUE(r.pass());
    EXPECT_TRUE(r.attribution.status == Attribution::Status::NoDivergence);
  }
}

TEST(Comparison, PerturbationIsLocalizedToTargetOperation) {
  Workload w = load("mlp_block.json");
  auto ref = make_cpu_backend();
  auto bad = mock("perturb", "act1");
  const ComparisonResult r = compare_backends(w, *ref, *bad, {});
  EXPECT_TRUE(r.executed);
  EXPECT_FALSE(r.pass());
  EXPECT_TRUE(has(r.diagnostics, "AXR-501"));
  EXPECT_TRUE(has(r.diagnostics, "AXR-506"));
  EXPECT_TRUE(r.attribution.status == Attribution::Status::Localized);
  EXPECT_EQ(r.attribution.operation, std::string("act1"));
  EXPECT_FALSE(r.attribution.facts.empty());
  EXPECT_FALSE(r.attribution.hypotheses.empty());
}

TEST(Comparison, NaNMismatch) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto bad = mock("nan");
  const ComparisonResult r = compare_backends(w, *ref, *bad, {});
  EXPECT_TRUE(has(r.diagnostics, "AXR-502"));
  EXPECT_EQ(r.attribution.operation, std::string("op1"));
}

TEST(Comparison, CandidateFailureIsReported) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto bad = mock("fail", "op2");
  const ComparisonResult r = compare_backends(w, *ref, *bad, {});
  EXPECT_FALSE(r.executed);
  EXPECT_TRUE(has(r.diagnostics, "AXR-406"));
}

TEST(Comparison, NondeterminismIsDetectedWithRepeat) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto flaky = mock("nondeterministic");
  CompareOptions o;
  o.repeat = 3;
  const ComparisonResult r = compare_backends(w, *ref, *flaky, o);
  EXPECT_TRUE(has(r.diagnostics, "AXR-505"));
  EXPECT_FALSE(flaky->capabilities().deterministic);
}

TEST(Comparison, MockRejectsStridedTensorsAndBadOptions) {
  const Workload w = load("residual_layernorm.json");  // strided X
  auto ref = make_cpu_backend();
  auto m = mock("none");
  const ComparisonResult r = compare_backends(w, *ref, *m, {});
  EXPECT_TRUE(has(r.diagnostics, "AXR-404"));
  bool threw = false;
  try {
    make_mock_backend({{"inject", "explode"}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

TEST(Comparison, LoosenedToleranceAcceptsSmallError) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto bad = mock("perturb");
  CompareOptions o;
  o.tolerance = Tolerance{1.0, 0.0};
  EXPECT_TRUE(compare_backends(w, *ref, *bad, o).pass());
}

TEST(Comparison, RunFilesRoundTrip) {
  const Workload w = load("mlp_block.json");
  auto cpu = make_cpu_backend();
  const RunResult a = run_workload(w, *cpu);
  const auto path = temp_file("run.json");
  {
    std::ofstream out(path);
    out << run_report_json("m.json", &w, a, {true, false});
  }
  Diagnostics d;
  std::string backend;
  auto loaded = load_run_tensors(path, w, d, &backend);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(backend, std::string("cpu"));
  const ComparisonResult r = compare_tensors(w, a.tensors, *loaded, {0.0, 0.0});
  EXPECT_TRUE(r.pass());  // shortest round-trip decimal: exact

  Workload other = w;
  other.tensors[0].shape = {1, 1};
  Diagnostics d2;
  EXPECT_FALSE(load_run_tensors(path, other, d2, nullptr).has_value());
  EXPECT_TRUE(has(d2.items(), "AXR-504"));
  std::filesystem::remove(path);
}

TEST(ManifestWriter, RoundTrips) {
  for (const char* name : {"matmul_relu.json", "mlp_block.json", "residual_layernorm.json"}) {
    const Workload w = load(name);
    auto again = parse_manifest(to_manifest_json(w));
    ASSERT_TRUE(again.ok());
    EXPECT_EQ(to_manifest_json(*again.workload), to_manifest_json(w));
    EXPECT_EQ(workload_fingerprint(*again.workload), workload_fingerprint(w));
  }
  Workload a = load("matmul_relu.json");
  Workload b = a;
  b.seed = 99;
  b.name = "renamed";
  EXPECT_EQ(workload_fingerprint(a), workload_fingerprint(b));
  b.tensors[0].shape = {4, 9};
  EXPECT_NE(workload_fingerprint(a), workload_fingerprint(b));
}

TEST(Fuzzing, CasesAreDeterministic) {
  const Workload w = load("mlp_block.json");
  FuzzOptions o;
  std::string d1, d2;
  const Workload a = mutate_workload(w, 1234, o, d1);
  const Workload b = mutate_workload(w, 1234, o, d2);
  EXPECT_EQ(d1, d2);
  EXPECT_EQ(to_manifest_json(a), to_manifest_json(b));
  std::string d3;
  EXPECT_NE(to_manifest_json(mutate_workload(w, 1235, o, d3)), to_manifest_json(a));
}

TEST(Fuzzing, ShapeMutationsKeepContractsValid) {
  const Workload w = load("mlp_block.json");
  FuzzOptions o;
  for (std::uint64_t s = 0; s < 50; ++s) {
    std::string desc;
    auto v = reparse(mutate_workload(w, s, o, desc));
    ASSERT_TRUE(v.has_value());
    Diagnostics d;
    validate_workload(*v, nullptr, d);
    EXPECT_FALSE(d.has_errors());
  }
}

TEST(Fuzzing, StridedLayoutKeepsDimensionOrder) {
  const Workload w = load("residual_layernorm.json");  // X is column-major [16, 32] strides [1, 16]
  FuzzOptions o;
  o.vary_values = false;
  std::string desc;
  const Workload v = mutate_workload(w, 7, o, desc);
  const TensorDescriptor* x = v.find_tensor("X");
  ASSERT_NE(x, nullptr);
  EXPECT_EQ(x->strides[0], 1);
  EXPECT_EQ(x->strides[1], x->shape[0]);
}

TEST(Fuzzing, FindsAndMinimizesRemainderBug) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto bad = mock("remainder-bug");
  EXPECT_TRUE(compare_backends(w, *ref, *bad, {}).pass());  // K = 8: the bug is invisible
  FuzzOptions o;
  o.seed = 42;
  o.cases = 60;
  const FuzzReport r = run_fuzz(w, *ref, *bad, o);
  EXPECT_GT(r.failed, 0);
  EXPECT_EQ(r.passed + r.failed + r.invalid + r.errors, 60);
  ASSERT_TRUE(r.minimized.has_value());
  const Workload& m = r.minimized->workload;
  EXPECT_EQ(m.operations.size(), 1u);
  EXPECT_TRUE(m.operations[0].type == OpType::MatMul);
  EXPECT_NE(m.find_tensor("A")->shape[1] % 4, 0);  // the failure needs K not divisible by 4
  EXPECT_FALSE(compare_backends(m, *ref, *bad, {}).pass());
}

TEST(Fuzzing, NoFailuresAgainstSameKernels) {
  const Workload w = load("matmul_relu.json");
  auto ref = make_cpu_backend();
  auto same = mock("none");
  FuzzOptions o;
  o.cases = 30;
  const FuzzReport r = run_fuzz(w, *ref, *same, o);
  EXPECT_EQ(r.failed, 0);
  EXPECT_FALSE(r.minimized.has_value());
}

TEST(Fuzzing, PruneKeepsOnlyAncestors) {
  const Workload w = load("mlp_block.json");
  auto sub = prune_to(w, "H1");
  ASSERT_TRUE(sub.has_value());
  EXPECT_EQ(sub->operations.size(), 2u);  // fc1, bias1
  EXPECT_EQ(sub->outputs, (std::vector<std::string>{"H1"}));
  EXPECT_FALSE(prune_to(w, "X").has_value());  // inputs are not produced
}

TEST(Benchmark, SummaryStatistics) {
  const SampleStats s = summarize({5, 1, 3, 2, 4});
  EXPECT_DOUBLE_EQ(s.median, 3.0);
  EXPECT_DOUBLE_EQ(s.mean, 3.0);
  EXPECT_DOUBLE_EQ(s.min, 1.0);
  EXPECT_DOUBLE_EQ(s.max, 5.0);
  EXPECT_DOUBLE_EQ(s.mad, 1.0);
  EXPECT_EQ(s.count, 5u);
}

namespace {

std::string write_benchmark(const std::string& name, const Workload& w, Backend& b, int iterations) {
  BenchmarkOptions o;
  o.warmup = 1;
  o.iterations = iterations;
  const BenchmarkResult r = run_benchmark(w, b, o);
  const auto path = temp_file(name);
  std::ofstream(path) << benchmark_json("m.json", w, r, "repro");
  return path.string();
}

}  // namespace

TEST(Benchmark, RunsAndWritesValidJson) {
  const Workload w = load("matmul_relu.json");
  auto cpu = make_cpu_backend();
  BenchmarkOptions o;
  o.warmup = 2;
  o.iterations = 5;
  const BenchmarkResult r = run_benchmark(w, *cpu, o);
  EXPECT_TRUE(r.ok);
  EXPECT_EQ(r.execution_ms.size(), 5u);
  EXPECT_TRUE(has(r.diagnostics, "AXR-606"));  // fewer than 10 iterations
  EXPECT_GT(r.tensor_bytes, 0);
  auto parsed = json::parse(benchmark_json("m.json", w, r, "x"));
  ASSERT_TRUE(parsed.value.has_value());
  EXPECT_EQ(parsed.value->find("format")->text, std::string("aixray.benchmark.v1"));
}

TEST(Benchmark, RegressionNeedsIndependentRuns) {
  const Workload w = load("matmul_relu.json");
  auto fast = make_mock_backend({{"inject", "none"}});
  auto slow = make_mock_backend({{"inject", "delay"}, {"delay_us", "3000"}});
  const std::string b1 = write_benchmark("b1.json", w, *fast, 10);
  const std::string c1 = write_benchmark("c1.json", w, *slow, 10);
  const RegressionResult single = compare_benchmark_files({b1}, {c1}, {});
  EXPECT_TRUE(single.status == RegressionResult::Status::PossibleRegression);
  EXPECT_TRUE(has(single.diagnostics, "AXR-601"));

  std::vector<std::filesystem::path> base{b1}, cur{c1};
  for (int i = 2; i <= 3; ++i) {
    base.emplace_back(write_benchmark("b" + std::to_string(i) + ".json", w, *fast, 10));
    cur.emplace_back(write_benchmark("c" + std::to_string(i) + ".json", w, *slow, 10));
  }
  const RegressionResult multi = compare_benchmark_files(base, cur, {});
  EXPECT_TRUE(multi.status == RegressionResult::Status::Regression);
  EXPECT_TRUE(has(multi.diagnostics, "AXR-602"));
  EXPECT_GT(multi.change_percent, 100.0);

  const RegressionResult same = compare_benchmark_files(base, base, {});
  EXPECT_TRUE(same.status == RegressionResult::Status::NoChange);

  // Different workloads cannot be compared.
  const std::string other = write_benchmark("o1.json", load("mlp_block.json"), *make_cpu_backend(), 10);
  const RegressionResult mixed = compare_benchmark_files({b1}, {other}, {});
  EXPECT_TRUE(mixed.status == RegressionResult::Status::NotComparable);
  EXPECT_TRUE(has(mixed.diagnostics, "AXR-604"));
  for (const auto& p : base) std::filesystem::remove(p);
  for (const auto& p : cur) std::filesystem::remove(p);
  std::filesystem::remove(other);
}

TEST(Report, RendersEveryFormat) {
  const Workload w = load("matmul_relu.json");
  auto cpu = make_cpu_backend();
  auto bad = mock("perturb");
  const RunResult run = run_workload(w, *cpu);
  const ComparisonResult cmp = compare_backends(w, *cpu, *bad, {});
  FuzzOptions fo;
  fo.cases = 5;
  const FuzzReport fz = run_fuzz(w, *cpu, *bad, fo);
  BenchmarkOptions bo;
  bo.iterations = 3;
  const BenchmarkResult bench = run_benchmark(w, *cpu, bo);

  const std::string docs[] = {run_report_json("m.json", &w, run, {false, true}),
                              comparison_json("m.json", w, cmp, "aixray compare m.json"),
                              fuzz_json("m.json", w, fz, {}, "aixray fuzz m.json"),
                              benchmark_json("m.json", w, bench, "aixray benchmark m.json")};
  for (const auto& text : docs) {
    auto parsed = json::parse(text);
    ASSERT_TRUE(parsed.value.has_value());
    std::string error;
    const auto md = markdown_report(*parsed.value, error);
    ASSERT_TRUE(md.has_value());
    EXPECT_TRUE(md->find("## Reproduction") != std::string::npos);
    EXPECT_TRUE(md->find("## Possible causes (hypotheses)") != std::string::npos ||
                md->find("## Methodology") != std::string::npos);
  }
  // Compare reports keep facts and hypotheses apart.
  auto parsed = json::parse(docs[1]);
  std::string error;
  const std::string md = *markdown_report(*parsed.value, error);
  EXPECT_TRUE(md.find("## Evidence (facts)") < md.find("## Possible causes (hypotheses)"));
  EXPECT_TRUE(md.find("**not verified**") != std::string::npos);

  auto unknown = json::parse(R"({"format": "something.else"})");
  EXPECT_FALSE(markdown_report(*unknown.value, error).has_value());
}

TEST(Registry, BuiltinsAndOptions) {
  const BackendRegistry r = BackendRegistry::with_builtin_backends();
  EXPECT_EQ(r.names(), (std::vector<std::string>{"cpu", "cpu-fast", "mock"}));
  EXPECT_EQ(r.create("nope"), nullptr);
  bool threw = false;
  try {
    r.create("cpu", {{"inject", "nan"}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

#ifdef AIXRAY_EXAMPLE_PLUGIN
TEST(Registry, LoadsExamplePlugin) {
  BackendRegistry r = BackendRegistry::with_builtin_backends();
  EXPECT_EQ(r.load_plugin(AIXRAY_EXAMPLE_PLUGIN), std::string("example"));
  auto plugin = r.create("example");
  ASSERT_NE(plugin, nullptr);
  EXPECT_EQ(plugin->capabilities().kind, std::string("plugin"));
  const Workload w = load("matmul_relu.json");
  auto cpu = make_cpu_backend();
  EXPECT_TRUE(compare_backends(w, *cpu, *plugin, {}).pass());
  bool threw = false;
  try {
    r.load_plugin("/nonexistent/plugin.so");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}
#endif
