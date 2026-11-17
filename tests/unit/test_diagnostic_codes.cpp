#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>

#include "aixray/diagnostics.hpp"

using namespace aixray;

TEST(DiagnosticCodes, AreUniqueWellFormedAndSorted) {
  std::set<std::string> seen;
  std::string previous;
  for (const auto& info : codes::all()) {
    const std::string code(info.code);
    EXPECT_EQ(code.size(), 7u);
    EXPECT_EQ(code.substr(0, 4), std::string("AXR-"));
    EXPECT_TRUE(seen.insert(code).second);
    EXPECT_LT(previous, code);
    EXPECT_FALSE(info.title.empty());
    previous = code;
  }
}

TEST(DiagnosticCodes, AreAllDocumented) {
  const auto doc_path = std::filesystem::path(AIXRAY_SOURCE_DIR) / "docs" / "diagnostic-codes.md";
  std::ifstream in(doc_path);
  ASSERT_TRUE(in.good());
  std::stringstream buffer;
  buffer << in.rdbuf();
  const std::string doc = buffer.str();
  for (const auto& info : codes::all()) {
    const std::string row = "| `" + std::string(info.code) + "` | " + std::string(to_string(info.severity)) + " |";
    EXPECT_TRUE(doc.find(row) != std::string::npos);
  }
}

TEST(DiagnosticCodes, TextAndJsonRendering) {
  Diagnostics diagnostics;
  auto& d = diagnostics.report(codes::kInvalidDimension, "Dimension 1 must be at least 1, got 0", "/tensors/0/shape/1",
                               json::SourcePos{6, 37});
  d.expected = {"integer >= 1"};
  d.received = {"0"};
  d.hint = "zero-sized tensors are not supported";

  const std::string text = format_text(diagnostics.items()[0], "m.json");
  EXPECT_EQ(text.rfind("m.json:6:37: error AXR-104: Dimension 1", 0), 0u);
  EXPECT_TRUE(text.find("  at:       /tensors/0/shape/1\n") != std::string::npos);
  EXPECT_TRUE(text.find("  expected: integer >= 1\n") != std::string::npos);

  const std::string json_text = to_json(diagnostics.items()[0]);
  auto parsed = json::parse(json_text);
  ASSERT_TRUE(parsed.value.has_value());
  EXPECT_EQ(parsed.value->find("code")->text, std::string("AXR-104"));
  EXPECT_EQ(parsed.value->find("severity")->text, std::string("error"));
  EXPECT_EQ(parsed.value->find("line")->as_int64(), std::optional<std::int64_t>(6));
  EXPECT_EQ(diagnostics.count(Severity::Error), 1u);
  EXPECT_TRUE(diagnostics.has_errors());
}
