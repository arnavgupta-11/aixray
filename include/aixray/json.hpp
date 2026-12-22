// Minimal JSON reader used for workload manifests.
//
// AIXRay keeps its own small parser so that every value carries a source
// position (line and column) for diagnostics, integers keep their exact
// lexeme (seeds are 64-bit), and the core library has no third-party
// dependency. See docs/design-decisions/0001-in-house-json-reader.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace aixray::json {

// 1-based line and byte column. line == 0 means "position unknown".
struct SourcePos {
  std::size_t line = 0;
  std::size_t column = 0;
};

enum class Type { Null, Bool, Number, String, Array, Object };

std::string_view type_name(Type type);

class Value {
 public:
  Type type = Type::Null;
  SourcePos pos;

  bool boolean = false;
  double number = 0.0;
  bool number_is_integer = false;  // lexeme has no fraction or exponent

  // Decoded content for strings; the exact source lexeme for numbers.
  std::string text;

  // Array elements, or object member values (parallel to `keys`).
  std::vector<Value> items;
  // Object member names in source order. Duplicates are preserved so the
  // manifest layer can report them.
  std::vector<std::string> keys;
  std::vector<SourcePos> key_pos;

  bool is(Type t) const { return type == t; }

  // First object member with this key, or nullptr (also for non-objects).
  const Value* find(std::string_view key) const;

  // Exact integer value, if this is an integer-valued number in range.
  std::optional<std::int64_t> as_int64() const;
  std::optional<std::uint64_t> as_uint64() const;
};

struct ParseError {
  std::string message;
  SourcePos pos;
};

struct ParseResult {
  std::optional<Value> value;
  std::optional<ParseError> error;
};

// Maximum nesting depth of arrays and objects accepted by parse().
inline constexpr std::size_t kMaxDepth = 128;

// Parses one complete JSON document (RFC 8259). A leading UTF-8 byte order
// mark is skipped. Non-finite numbers and lone UTF-16 surrogates are rejected.
ParseResult parse(std::string_view input);

// Returns `text` as a quoted JSON string literal.
std::string quote(std::string_view text);

// ["a","b"]: a JSON array of quoted strings, joined with `separator`.
std::string string_array(const std::vector<std::string>& values, std::string_view separator = ",");

// Shortest round-trip decimal form of a finite double, for JSON output.
std::string format_number(double value);

}  // namespace aixray::json
