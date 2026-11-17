#include <gtest/gtest.h>

#include <string>

#include "aixray/json.hpp"

using aixray::json::parse;
using aixray::json::Type;

TEST(Json, ParsesScalars) {
  auto r = parse("[true, false, null, -12, 3.5e2, \"hi\"]");
  ASSERT_TRUE(r.value.has_value());
  const auto& items = r.value->items;
  ASSERT_EQ(items.size(), 6u);
  EXPECT_TRUE(items[0].is(Type::Bool) && items[0].boolean);
  EXPECT_TRUE(items[1].is(Type::Bool) && !items[1].boolean);
  EXPECT_TRUE(items[2].is(Type::Null));
  EXPECT_EQ(items[3].as_int64(), std::optional<std::int64_t>(-12));
  EXPECT_DOUBLE_EQ(items[4].number, 350.0);
  EXPECT_FALSE(items[4].number_is_integer);
  EXPECT_EQ(items[5].text, std::string("hi"));
}

TEST(Json, KeepsObjectOrderAndDuplicates) {
  auto r = parse(R"({"b": 1, "a": 2, "b": 3})");
  ASSERT_TRUE(r.value.has_value());
  ASSERT_EQ(r.value->keys.size(), 3u);
  EXPECT_EQ(r.value->keys[0], std::string("b"));
  EXPECT_EQ(r.value->keys[2], std::string("b"));
  EXPECT_EQ(r.value->find("b")->text, std::string("1"));  // first occurrence
  EXPECT_EQ(r.value->find("missing"), nullptr);
}

TEST(Json, TracksLineAndColumn) {
  auto r = parse("{\n  \"a\": [1,\n        22]\n}");
  ASSERT_TRUE(r.value.has_value());
  const auto& second = r.value->find("a")->items[1];
  EXPECT_EQ(second.pos.line, 3u);
  EXPECT_EQ(second.pos.column, 9u);
  EXPECT_EQ(r.value->key_pos[0].line, 2u);
  EXPECT_EQ(r.value->key_pos[0].column, 3u);
}

TEST(Json, DecodesEscapesAndSurrogatePairs) {
  auto r = parse(R"("a\"b\\c\/\n\u00e9\ud83d\ude00")");
  ASSERT_TRUE(r.value.has_value());
  EXPECT_EQ(r.value->text, std::string("a\"b\\c/\n\xC3\xA9\xF0\x9F\x98\x80"));
}

TEST(Json, Exact64BitIntegers) {
  auto r = parse("[18446744073709551615, 9223372036854775807, -9223372036854775808, 1.0, 1e3]");
  ASSERT_TRUE(r.value.has_value());
  const auto& v = r.value->items;
  EXPECT_EQ(v[0].as_uint64(), std::optional<std::uint64_t>(18446744073709551615ull));
  EXPECT_FALSE(v[0].as_int64().has_value());
  EXPECT_EQ(v[1].as_int64(), std::optional<std::int64_t>(9223372036854775807ll));
  EXPECT_TRUE(v[2].as_int64().has_value());
  EXPECT_FALSE(v[2].as_uint64().has_value());
  EXPECT_FALSE(v[3].as_int64().has_value());  // 1.0 is not an integer lexeme
  EXPECT_FALSE(v[4].as_int64().has_value());
}

TEST(Json, RejectsMalformedDocuments) {
  const char* bad[] = {
      "",                 // empty
      "{\"a\": 1,}",      // trailing comma in object
      "[1, 2,]",          // trailing comma in array
      "01",               // leading zero
      "1.",               // missing fraction digits
      "-",                // bare minus
      "\"abc",            // unterminated string
      "\"a\tb\"",         // raw control character
      "\"\\x\"",          // invalid escape
      "\"\\ud800\"",      // lone high surrogate
      "\"\\udc00\"",      // lone low surrogate
      "{\"a\" 1}",        // missing colon
      "[1] 2",            // trailing content
      "tru",              // bad literal
      "1e999",            // overflows double
      "{'a': 1}",         // single quotes
      "// comment\n{}",   // comments are not JSON
  };
  for (const char* text : bad) {
    auto r = parse(text);
    EXPECT_FALSE(r.value.has_value());
    EXPECT_TRUE(r.error.has_value());
  }
}

TEST(Json, ReportsErrorPosition) {
  auto r = parse("{\n  \"a\": [1, 2,]\n}");
  ASSERT_TRUE(r.error.has_value());
  EXPECT_EQ(r.error->pos.line, 2u);
}

TEST(Json, UnderflowIsZeroNotError) {
  auto r = parse("1e-400");
  ASSERT_TRUE(r.value.has_value());
  EXPECT_DOUBLE_EQ(r.value->number, 0.0);
}

TEST(Json, EnforcesDepthLimit) {
  std::string deep(aixray::json::kMaxDepth + 1, '[');
  deep += std::string(aixray::json::kMaxDepth + 1, ']');
  EXPECT_TRUE(parse(deep).error.has_value());
  std::string ok(aixray::json::kMaxDepth, '[');
  ok += std::string(aixray::json::kMaxDepth, ']');
  EXPECT_TRUE(parse(ok).value.has_value());
}

TEST(Json, SkipsByteOrderMark) {
  EXPECT_TRUE(parse("\xEF\xBB\xBF{}").value.has_value());
}

TEST(Json, QuoteRoundTrips) {
  const std::string original = "line\nquote\"tab\tctrl\x01";
  auto r = parse(aixray::json::quote(original));
  ASSERT_TRUE(r.value.has_value());
  EXPECT_EQ(r.value->text, original);
}

TEST(Json, FormatNumberIsShortest) {
  EXPECT_EQ(aixray::json::format_number(1e-5), std::string("1e-05"));
  EXPECT_EQ(aixray::json::format_number(0.0001), std::string("1e-04"));
  EXPECT_EQ(aixray::json::format_number(2.0), std::string("2"));
  EXPECT_EQ(aixray::json::format_number(0.5), std::string("0.5"));
}
