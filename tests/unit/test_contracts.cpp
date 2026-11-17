#include <gtest/gtest.h>

#include <string>

#include "aixray/contract.hpp"
#include "aixray/manifest.hpp"

using namespace aixray;

namespace {

// Builds a manifest with the given tensors and operations JSON fragments.
std::string manifest(const std::string& tensors, const std::string& operations) {
  return R"({"schema_version": "1.0", "name": "c", "seed": 1, "tensors": [)" + tensors + R"(], "operations": [)" +
         operations + "]}";
}

std::vector<Diagnostic> contracts(const std::string& text) {
  auto parsed = parse_manifest(text);
  if (!parsed.ok()) throw std::runtime_error("test manifest is invalid: " + parsed.diagnostics.front().message);
  Diagnostics d;
  validate_contracts(*parsed.workload, d);
  return d.items();
}

bool has(const std::vector<Diagnostic>& ds, const std::string& code) {
  for (const auto& d : ds) {
    if (d.code == code) return true;
  }
  return false;
}

std::string t(const std::string& id, const std::string& shape, const std::string& dtype = "f32",
              const std::string& extra = "") {
  return R"({"id": ")" + id + R"(", "shape": )" + shape + R"(, "dtype": ")" + dtype + "\"" + extra + "}";
}

std::string op(const std::string& type, const std::string& inputs, const std::string& output,
               const std::string& attributes = "") {
  return R"({"id": "o", "type": ")" + type + R"(", "inputs": )" + inputs + R"(, "outputs": [")" + output + "\"]" +
         (attributes.empty() ? "" : R"(, "attributes": )" + attributes) + "}";
}

}  // namespace

TEST(Contracts, BroadcastShapes) {
  using V = std::vector<std::int64_t>;
  EXPECT_EQ(broadcast_shapes(V{4, 1, 3}, V{5, 1}), std::optional<V>(V{4, 5, 3}));
  EXPECT_EQ(broadcast_shapes(V{3}, V{2, 3}), std::optional<V>(V{2, 3}));
  EXPECT_EQ(broadcast_shapes(V{2, 3}, V{2, 3}), std::optional<V>(V{2, 3}));
  EXPECT_FALSE(broadcast_shapes(V{2, 3}, V{3, 2}).has_value());
}

TEST(Contracts, ValidWorkloadsHaveNoDiagnostics) {
  EXPECT_TRUE(contracts(manifest(t("a", "[4, 8]") + "," + t("b", "[8, 6]") + "," + t("c", "[4, 6]"),
                                 op("matmul", R"(["a", "b"])", "c")))
                  .empty());
  EXPECT_TRUE(contracts(manifest(t("a", "[2, 3]") + "," + t("b", "[3]") + "," + t("c", "[2, 3]"),
                                 op("add", R"(["a", "b"])", "c")))
                  .empty());
  EXPECT_TRUE(contracts(manifest(t("x", "[2, 5]") + "," + t("g", "[2]") + "," + t("b", "[2]") + "," + t("y", "[2, 5]"),
                                 op("layernorm", R"(["x", "g", "b"])", "y", R"({"axis": 0})")))
                  .empty());
}

TEST(Contracts, DTypeRules) {
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2]") + "," + t("b", "[2]", "f64") + "," + t("c", "[2]"),
                                     op("add", R"(["a", "b"])", "c"))),
                  "AXR-301"));
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2]", "bool") + "," + t("c", "[2]", "bool"), op("relu", R"(["a"])", "c"))),
                  "AXR-302"));
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2]", "i32") + "," + t("c", "[2]", "i32"), op("softmax", R"(["a"])", "c"))),
                  "AXR-302"));
  EXPECT_TRUE(contracts(manifest(t("a", "[2]", "i32") + "," + t("c", "[2]", "i32"), op("relu", R"(["a"])", "c")))
                  .empty());
}

TEST(Contracts, ShapeRules) {
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2, 3]") + "," + t("b", "[3, 2]") + "," + t("c", "[2, 3]"),
                                     op("add", R"(["a", "b"])", "c"))),
                  "AXR-304"));
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2, 3]") + "," + t("b", "[3]") + "," + t("c", "[3]"),
                                     op("multiply", R"(["a", "b"])", "c"))),
                  "AXR-303"));
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2, 3]") + "," + t("c", "[3, 2]"), op("relu", R"(["a"])", "c"))),
                  "AXR-303"));
}

TEST(Contracts, MatMulRules) {
  EXPECT_TRUE(has(contracts(manifest(t("a", "[2, 3, 4]") + "," + t("b", "[4, 2]") + "," + t("c", "[2, 2]"),
                                     op("matmul", R"(["a", "b"])", "c"))),
                  "AXR-305"));
  const auto inner = contracts(manifest(t("a", "[4, 8]") + "," + t("b", "[6, 8]") + "," + t("c", "[4, 8]"),
                                        op("matmul", R"(["a", "b"])", "c")));
  ASSERT_TRUE(has(inner, "AXR-306"));
  EXPECT_EQ(inner.front().received, (std::vector<std::string>{"a [4, 8] f32", "b [6, 8] f32"}));
  EXPECT_TRUE(has(contracts(manifest(t("a", "[4, 8]") + "," + t("b", "[8, 6]") + "," + t("c", "[6, 4]"),
                                     op("matmul", R"(["a", "b"])", "c"))),
                  "AXR-303"));
}

TEST(Contracts, LayerNormParameterShapes) {
  EXPECT_TRUE(has(contracts(manifest(t("x", "[2, 5]") + "," + t("g", "[2]") + "," + t("b", "[5]") + "," + t("y", "[2, 5]"),
                                     op("layernorm", R"(["x", "g", "b"])", "y"))),
                  "AXR-307"));
}

TEST(Contracts, OutputMustNotOverlap) {
  const auto ds = contracts(manifest(
      t("a", "[2, 2]") + "," + t("c", "[2, 2]", "f32", R"(, "layout": "strided", "strides": [1, 1])"),
      op("relu", R"(["a"])", "c")));
  EXPECT_TRUE(has(ds, "AXR-308"));
}

TEST(Contracts, DiagnosticsPointAtOperation) {
  const auto ds = contracts(manifest(t("a", "[2, 3]") + "," + t("b", "[3, 2]") + "," + t("c", "[2, 3]"),
                                     op("add", R"(["a", "b"])", "c")));
  ASSERT_EQ(ds.size(), 1u);
  EXPECT_EQ(ds[0].path, std::string("/operations/0"));
  EXPECT_EQ(ds[0].pos.line, 1u);
  EXPECT_GT(ds[0].pos.column, 1u);
}
