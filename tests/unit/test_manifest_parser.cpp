#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "aixray/execution.hpp"
#include "aixray/manifest.hpp"

using namespace aixray;

namespace {

// A small valid manifest. Tests derive invalid variants by replacing one
// fragment of text.
const std::string kBase = R"({
  "schema_version": "1.0",
  "name": "base",
  "seed": 42,
  "tensors": [
    {"id": "A", "shape": [4, 8], "dtype": "f32"},
    {"id": "B", "shape": [8, 6], "dtype": "f32"},
    {"id": "C", "shape": [4, 6], "dtype": "f32"},
    {"id": "D", "shape": [4, 6], "dtype": "f32"}
  ],
  "operations": [
    {"id": "op1", "type": "matmul", "inputs": ["A", "B"], "outputs": ["C"]},
    {"id": "op2", "type": "relu", "inputs": ["C"], "outputs": ["D"]}
  ]
})";

std::string replace(std::string text, const std::string& from, const std::string& to) {
  const auto pos = text.find(from);
  if (pos == std::string::npos) throw std::runtime_error("fragment not found in test manifest: " + from);
  text.replace(pos, from.size(), to);
  return text;
}

ManifestResult parse_with(const std::string& from, const std::string& to) {
  return parse_manifest(replace(kBase, from, to));
}

const Diagnostic* find_code(const ManifestResult& r, const std::string& code) {
  for (const auto& d : r.diagnostics) {
    if (d.code == code) return &d;
  }
  return nullptr;
}

bool has_code(const ManifestResult& r, const std::string& code) { return find_code(r, code) != nullptr; }

}  // namespace

TEST(Manifest, ParsesValidManifest) {
  const auto r = parse_manifest(kBase);
  ASSERT_TRUE(r.ok());
  EXPECT_TRUE(r.diagnostics.empty());
  const Workload& w = *r.workload;
  EXPECT_EQ(w.name, std::string("base"));
  EXPECT_EQ(w.seed, 42u);
  ASSERT_EQ(w.tensors.size(), 4u);
  EXPECT_EQ(w.tensors[0].strides, (std::vector<std::int64_t>{8, 1}));
  EXPECT_TRUE(w.tensors[0].layout == Layout::Contiguous);
  ASSERT_EQ(w.operations.size(), 2u);
  EXPECT_TRUE(w.operations[0].type == OpType::MatMul);
  EXPECT_EQ(w.execution_order, (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(w.inputs, (std::vector<std::string>{"A", "B"}));
  EXPECT_EQ(w.outputs, (std::vector<std::string>{"D"}));
  EXPECT_FALSE(w.outputs_declared);
  EXPECT_DOUBLE_EQ(w.tolerance.atol, 1e-5);
  EXPECT_DOUBLE_EQ(w.tolerance.rtol, 1e-4);
}

TEST(Manifest, ExampleManifestsAreValid) {
  const auto dir = std::filesystem::path(AIXRAY_SOURCE_DIR) / "examples" / "valid";
  int count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() != ".json") continue;
    const auto r = load_manifest(entry.path());
    EXPECT_TRUE(r.ok());
    EXPECT_TRUE(r.diagnostics.empty());
    ++count;
  }
  EXPECT_GT(count, 0);
}

TEST(Manifest, InvalidExamplesReportTheirCode) {
  const auto dir = std::filesystem::path(AIXRAY_SOURCE_DIR) / "examples" / "invalid";
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() != ".json") continue;
    const std::string code = entry.path().filename().string().substr(0, 7);
    // Full validation: manifest rules plus operation contracts.
    const auto r = validate_workload_file(entry.path(), nullptr);
    EXPECT_FALSE(r.ok());
    bool found = false;
    for (const auto& d : r.diagnostics) found = found || d.code == code;
    EXPECT_TRUE(found);
  }
}

TEST(Manifest, MalformedJsonHasPosition) {
  const auto r = parse_manifest("{\n  \"schema_version\": \"1.0\",\n}");
  ASSERT_FALSE(r.ok());
  ASSERT_EQ(r.diagnostics.size(), 1u);
  EXPECT_EQ(r.diagnostics[0].code, std::string("AXR-002"));
  EXPECT_EQ(r.diagnostics[0].pos.line, 3u);
}

TEST(Manifest, RootMustBeObject) {
  EXPECT_TRUE(has_code(parse_manifest("[1, 2]"), "AXR-003"));
}

TEST(Manifest, MissingFields) {
  const auto r = parse_with(R"("seed": 42,)", "");
  ASSERT_FALSE(r.ok());
  const Diagnostic* d = find_code(r, "AXR-004");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->message.find("seed") != std::string::npos);
  EXPECT_TRUE(has_code(parse_with(R"({"id": "A", "shape": [4, 8], "dtype": "f32"})", R"({"id": "A", "shape": [4, 8]})"),
                       "AXR-004"));
}

TEST(Manifest, WrongTypes) {
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42)", R"("seed": "42")"), "AXR-005"));
  EXPECT_TRUE(has_code(parse_with("[4, 8]", "[4, 8.5]"), "AXR-005"));
  EXPECT_TRUE(has_code(parse_with(R"(["A", "B"])", R"(["A", 2])"), "AXR-005"));
}

TEST(Manifest, UnsupportedSchemaStopsEarly) {
  const auto r = parse_with(R"("1.0")", R"("2.0")");
  ASSERT_EQ(r.diagnostics.size(), 1u);
  EXPECT_EQ(r.diagnostics[0].code, std::string("AXR-006"));
  EXPECT_EQ(r.diagnostics[0].expected, (std::vector<std::string>{"1.0"}));
}

TEST(Manifest, UnknownFieldIsWarningWithSuggestion) {
  const auto r = parse_with(R"("name": "base",)", R"("name": "base", "descripton": "typo",)");
  EXPECT_TRUE(r.ok());
  const Diagnostic* d = find_code(r, "AXR-007");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->severity == Severity::Warning);
  EXPECT_EQ(d->path, std::string("/descripton"));
  EXPECT_TRUE(d->hint.find("description") != std::string::npos);
}

TEST(Manifest, DuplicateKeyIsError) {
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42,)", R"("seed": 42, "seed": 43,)"), "AXR-008"));
}

TEST(Manifest, InvalidValues) {
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42)", R"("seed": -1)"), "AXR-009"));
  EXPECT_TRUE(has_code(parse_with(R"("name": "base")", R"("name": "has space")"), "AXR-009"));
  const auto big_seed = parse_with(R"("seed": 42)", R"("seed": 18446744073709551615)");
  ASSERT_TRUE(big_seed.ok());
  EXPECT_EQ(big_seed.workload->seed, 18446744073709551615ull);
}

TEST(Manifest, EmptyLists) {
  const auto r = parse_manifest(R"({"schema_version": "1.0", "name": "e", "seed": 1, "tensors": [], "operations": []})");
  EXPECT_TRUE(has_code(r, "AXR-010"));
}

TEST(Manifest, TensorIdRules) {
  EXPECT_TRUE(has_code(parse_with(R"({"id": "D")", R"({"id": "1D")"), "AXR-101"));
  EXPECT_TRUE(has_code(parse_with(R"({"id": "D")", R"({"id": "C")"), "AXR-102"));
}

TEST(Manifest, ShapeRules) {
  EXPECT_TRUE(has_code(parse_with("[4, 8]", "[]"), "AXR-103"));
  EXPECT_TRUE(has_code(parse_with("[4, 8]", "[1, 1, 1, 1, 1, 1, 1, 1, 1]"), "AXR-103"));
  const auto r = parse_with("[4, 8]", "[4, 0]");
  const Diagnostic* d = find_code(r, "AXR-104");
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->path, std::string("/tensors/0/shape/1"));
  EXPECT_EQ(d->pos.line, 6u);
}

TEST(Manifest, ReportsSeveralIndependentErrorsInOneRun) {
  std::string text = replace(kBase, "[4, 8]", "[4, 0]");
  text = replace(text, R"("shape": [8, 6], "dtype": "f32")", R"("shape": [8, 6], "dtype": "float32")");
  const auto r = parse_manifest(text);
  EXPECT_TRUE(has_code(r, "AXR-104"));
  EXPECT_TRUE(has_code(r, "AXR-105"));
}

TEST(Manifest, UnknownDTypeSuggestsCanonicalName) {
  const auto r = parse_with(R"("shape": [8, 6], "dtype": "f32")", R"("shape": [8, 6], "dtype": "float32")");
  const Diagnostic* d = find_code(r, "AXR-105");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->hint.find("'f32'") != std::string::npos);
}

TEST(Manifest, LayoutRules) {
  EXPECT_TRUE(has_code(parse_with(R"("shape": [4, 8], "dtype": "f32")",
                                  R"("shape": [4, 8], "dtype": "f32", "layout": "row_major")"),
                       "AXR-106"));
  EXPECT_TRUE(has_code(parse_with(R"("shape": [4, 8], "dtype": "f32")",
                                  R"("shape": [4, 8], "dtype": "f32", "strides": [1])"),
                       "AXR-107"));
  EXPECT_TRUE(has_code(parse_with(R"("shape": [4, 8], "dtype": "f32")",
                                  R"("shape": [4, 8], "dtype": "f32", "layout": "strided", "strides": [0, 1])"),
                       "AXR-108"));
  // Contiguous layout with transposed strides.
  const auto mismatch = parse_with(R"("shape": [4, 8], "dtype": "f32")",
                                   R"("shape": [4, 8], "dtype": "f32", "strides": [1, 4])");
  const Diagnostic* d = find_code(mismatch, "AXR-109");
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->expected, (std::vector<std::string>{"strides [8, 1] (row-major)"}));
  // Strided layout without strides.
  EXPECT_TRUE(has_code(parse_with(R"("shape": [4, 8], "dtype": "f32")",
                                  R"("shape": [4, 8], "dtype": "f32", "layout": "strided")"),
                       "AXR-109"));
}

TEST(Manifest, ExplicitRowMajorStridesAreAccepted) {
  const auto r = parse_with(R"("shape": [4, 8], "dtype": "f32")",
                            R"("shape": [4, 8], "dtype": "f32", "layout": "contiguous", "strides": [8, 1])");
  EXPECT_TRUE(r.ok());
  EXPECT_TRUE(r.diagnostics.empty());
}

TEST(Manifest, StridedLayout) {
  const auto r = parse_with(R"("shape": [4, 8], "dtype": "f32")",
                            R"("shape": [4, 8], "dtype": "f32", "layout": "strided", "strides": [1, 4])");
  ASSERT_TRUE(r.ok());
  EXPECT_TRUE(r.workload->tensors[0].layout == Layout::Strided);
  EXPECT_EQ(r.workload->tensors[0].strides, (std::vector<std::int64_t>{1, 4}));
}

TEST(Manifest, OverlappingStridesWarn) {
  const auto r = parse_with(R"("shape": [4, 8], "dtype": "f32")",
                            R"("shape": [4, 8], "dtype": "f32", "layout": "strided", "strides": [4, 1])");
  EXPECT_TRUE(r.ok());
  const Diagnostic* d = find_code(r, "AXR-111");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->severity == Severity::Warning);
}

TEST(Manifest, TensorTooLarge) {
  EXPECT_TRUE(has_code(parse_with("[4, 8]", "[4294967296, 4294967296]"), "AXR-110"));
}

TEST(Manifest, OperationRules) {
  EXPECT_TRUE(has_code(parse_with(R"("id": "op2")", R"("id": "op 2")"), "AXR-201"));
  EXPECT_TRUE(has_code(parse_with(R"("id": "op2")", R"("id": "op1")"), "AXR-202"));
  const auto unsupported = parse_with(R"("type": "matmul")", R"("type": "MatMul")");
  const Diagnostic* d = find_code(unsupported, "AXR-203");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->hint.find("'matmul'") != std::string::npos);
  EXPECT_TRUE(has_code(parse_with(R"(["A", "B"])", R"(["A"])"), "AXR-204"));
  EXPECT_TRUE(has_code(parse_with(R"("outputs": ["C"])", R"("outputs": ["C", "D"])"), "AXR-205"));
}

TEST(Manifest, LayerNormArity) {
  std::string text = replace(kBase, R"("type": "relu", "inputs": ["C"])", R"("type": "layernorm", "inputs": ["C", "A"])");
  EXPECT_TRUE(has_code(parse_manifest(text), "AXR-204"));
}

TEST(Manifest, UndeclaredTensorSuggestsClosestId) {
  const auto r = parse_with(R"(["A", "B"])", R"(["A", "Bb"])");
  const Diagnostic* d = find_code(r, "AXR-206");
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->path, std::string("/operations/0/inputs/1"));
  EXPECT_TRUE(d->hint.find("'B'") != std::string::npos);
}

TEST(Manifest, ProducerRules) {
  EXPECT_TRUE(has_code(parse_with(R"("inputs": ["C"], "outputs": ["D"])", R"("inputs": ["A"], "outputs": ["C"])"),
                       "AXR-207"));
  EXPECT_TRUE(has_code(parse_with(R"("inputs": ["C"], "outputs": ["D"])", R"("inputs": ["D"], "outputs": ["D"])"),
                       "AXR-208"));
}

TEST(Manifest, Attributes) {
  const std::string softmax = replace(kBase, R"("type": "relu", "inputs": ["C"], "outputs": ["D"])",
                                      R"("type": "softmax", "inputs": ["C"], "outputs": ["D"], "attributes": {"axis": 0})");
  const auto ok = parse_manifest(softmax);
  ASSERT_TRUE(ok.ok());
  EXPECT_EQ(ok.workload->operations[1].attributes.axis, 0);

  EXPECT_TRUE(has_code(parse_manifest(replace(softmax, R"("axis": 0)", R"("axis": 2)")), "AXR-209"));
  EXPECT_TRUE(has_code(parse_manifest(replace(softmax, R"("axis": 0)", R"("axis": -3)")), "AXR-209"));
  EXPECT_TRUE(has_code(parse_manifest(replace(softmax, R"("axis": 0)", R"("epsilon": 0.1)")), "AXR-209"));
  EXPECT_TRUE(has_code(parse_with(R"("outputs": ["D"])", R"("outputs": ["D"], "attributes": {"axis": 1})"), "AXR-209"));

  const std::string layernorm = replace(kBase, R"("type": "relu", "inputs": ["C"], "outputs": ["D"])",
                                        R"("type": "layernorm", "inputs": ["C"], "outputs": ["D"], "attributes": {"epsilon": 0})");
  EXPECT_TRUE(has_code(parse_manifest(layernorm), "AXR-209"));
}

TEST(Manifest, LayerNormDefaults) {
  const auto r = parse_with(R"("type": "relu")", R"("type": "layernorm")");
  ASSERT_TRUE(r.ok());
  EXPECT_EQ(r.workload->operations[1].attributes.axis, -1);
  EXPECT_DOUBLE_EQ(r.workload->operations[1].attributes.epsilon, 1e-5);
}

TEST(Manifest, Cycle) {
  const auto r = parse_manifest(R"({"schema_version": "1.0", "name": "c", "seed": 1,
    "tensors": [{"id": "A", "shape": [2], "dtype": "f32"}, {"id": "B", "shape": [2], "dtype": "f32"},
                {"id": "C", "shape": [2], "dtype": "f32"}],
    "operations": [{"id": "p", "type": "add", "inputs": ["A", "C"], "outputs": ["B"]},
                   {"id": "q", "type": "relu", "inputs": ["B"], "outputs": ["C"]}]})");
  const Diagnostic* d = find_code(r, "AXR-210");
  ASSERT_NE(d, nullptr);
  EXPECT_TRUE(d->message.find("p, q") != std::string::npos);
}

TEST(Manifest, DeclaredOutputs) {
  const auto declared = parse_with(R"("seed": 42,)", R"("seed": 42, "outputs": ["C", "D"],)");
  ASSERT_TRUE(declared.ok());
  EXPECT_TRUE(declared.workload->outputs_declared);
  EXPECT_EQ(declared.workload->outputs, (std::vector<std::string>{"C", "D"}));

  EXPECT_TRUE(has_code(parse_with(R"("seed": 42,)", R"("seed": 42, "outputs": ["A"],)"), "AXR-212"));
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42,)", R"("seed": 42, "outputs": ["Z"],)"), "AXR-206"));
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42,)", R"("seed": 42, "outputs": ["D", "D"],)"), "AXR-009"));
}

TEST(Manifest, UnusedTensorWarns) {
  const auto r = parse_with(R"({"id": "D", "shape": [4, 6], "dtype": "f32"})",
                            R"({"id": "D", "shape": [4, 6], "dtype": "f32"}, {"id": "spare", "shape": [1], "dtype": "f32"})");
  EXPECT_TRUE(r.ok());
  const Diagnostic* d = find_code(r, "AXR-211");
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->path, std::string("/tensors/4"));
}

TEST(Manifest, ChecksAndRequirements) {
  const auto r = parse_with(R"("seed": 42,)",
                            R"("seed": 42, "checks": {"atol": 0.001, "rtol": 0}, "requirements": {"backends": ["cpu", "mock"]},)");
  ASSERT_TRUE(r.ok());
  EXPECT_DOUBLE_EQ(r.workload->tolerance.atol, 0.001);
  EXPECT_DOUBLE_EQ(r.workload->tolerance.rtol, 0.0);
  EXPECT_EQ(r.workload->required_backends, (std::vector<std::string>{"cpu", "mock"}));
  EXPECT_TRUE(has_code(parse_with(R"("seed": 42,)", R"("seed": 42, "checks": {"atol": -1},)"), "AXR-009"));
}

TEST(Manifest, GraphPhaseSkippedAfterStructuralErrors) {
  // A bad dtype must not cascade into "undeclared tensor" errors for B.
  const auto r = parse_with(R"("shape": [8, 6], "dtype": "f32")", R"("shape": [8, 6], "dtype": "f99")");
  EXPECT_TRUE(has_code(r, "AXR-105"));
  EXPECT_FALSE(has_code(r, "AXR-206"));
}

TEST(Manifest, MissingFileIsDiagnostic) {
  const auto r = load_manifest("/nonexistent/aixray/manifest.json");
  ASSERT_EQ(r.diagnostics.size(), 1u);
  EXPECT_EQ(r.diagnostics[0].code, std::string("AXR-001"));
}
