#include "aixray/json.hpp"

#include <charconv>
#include <cstdio>
#include <system_error>
#include <utility>

namespace aixray::json {

std::string_view type_name(Type type) {
  switch (type) {
    case Type::Null: return "null";
    case Type::Bool: return "boolean";
    case Type::Number: return "number";
    case Type::String: return "string";
    case Type::Array: return "array";
    case Type::Object: return "object";
  }
  return "unknown";
}

const Value* Value::find(std::string_view key) const {
  if (type != Type::Object) return nullptr;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (keys[i] == key) return &items[i];
  }
  return nullptr;
}

std::optional<std::int64_t> Value::as_int64() const {
  if (type != Type::Number || !number_is_integer) return std::nullopt;
  std::int64_t out = 0;
  const char* first = text.data();
  const char* last = first + text.size();
  auto [ptr, ec] = std::from_chars(first, last, out);
  if (ec != std::errc{} || ptr != last) return std::nullopt;
  return out;
}

std::optional<std::uint64_t> Value::as_uint64() const {
  if (type != Type::Number || !number_is_integer) return std::nullopt;
  if (text == "-0") return 0;
  if (!text.empty() && text.front() == '-') return std::nullopt;
  std::uint64_t out = 0;
  const char* first = text.data();
  const char* last = first + text.size();
  auto [ptr, ec] = std::from_chars(first, last, out);
  if (ec != std::errc{} || ptr != last) return std::nullopt;
  return out;
}

namespace {

struct Failure {
  ParseError error;
};

std::string printable(char c) {
  const auto u = static_cast<unsigned char>(c);
  if (u >= 0x20 && u < 0x7f) return std::string(1, c);
  char buf[8];
  std::snprintf(buf, sizeof buf, "\\x%02X", static_cast<unsigned>(u));
  return buf;
}

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

class Parser {
 public:
  explicit Parser(std::string_view input) : in_(input) {
    if (in_.substr(0, 3) == "\xEF\xBB\xBF") in_.remove_prefix(3);
  }

  Value parse_document() {
    skip_whitespace();
    if (at_end()) fail("empty document; expected a JSON value");
    Value v = parse_value(0);
    skip_whitespace();
    if (!at_end()) fail("unexpected '" + printable(peek()) + "' after the top-level value");
    return v;
  }

 private:
  std::string_view in_;
  std::size_t i_ = 0;
  std::size_t line_ = 1;
  std::size_t col_ = 1;

  bool at_end() const { return i_ >= in_.size(); }
  char peek() const { return in_[i_]; }
  SourcePos here() const { return {line_, col_}; }

  [[noreturn]] void fail(std::string message) const { fail_at(std::move(message), here()); }
  [[noreturn]] static void fail_at(std::string message, SourcePos pos) {
    throw Failure{ParseError{std::move(message), pos}};
  }

  char take() {
    const char c = in_[i_++];
    if (c == '\n') {
      ++line_;
      col_ = 1;
    } else {
      ++col_;
    }
    return c;
  }

  void skip_whitespace() {
    while (!at_end()) {
      const char c = peek();
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
      take();
    }
  }

  void expect_literal(std::string_view literal) {
    if (in_.substr(i_, literal.size()) != literal) {
      fail("invalid literal; expected '" + std::string(literal) + "'");
    }
    for (std::size_t k = 0; k < literal.size(); ++k) take();
  }

  Value parse_value(std::size_t depth) {
    if (at_end()) fail("unexpected end of input; expected a value");
    Value v;
    v.pos = here();
    const char c = peek();
    switch (c) {
      case '{':
        if (depth >= kMaxDepth) fail("nesting is deeper than " + std::to_string(kMaxDepth) + " levels");
        parse_object(v, depth + 1);
        break;
      case '[':
        if (depth >= kMaxDepth) fail("nesting is deeper than " + std::to_string(kMaxDepth) + " levels");
        parse_array(v, depth + 1);
        break;
      case '"':
        v.type = Type::String;
        v.text = parse_string();
        break;
      case 't':
        expect_literal("true");
        v.type = Type::Bool;
        v.boolean = true;
        break;
      case 'f':
        expect_literal("false");
        v.type = Type::Bool;
        break;
      case 'n': expect_literal("null"); break;
      default:
        if (c == '-' || (c >= '0' && c <= '9')) {
          parse_number(v);
        } else {
          fail("unexpected character '" + printable(c) + "'; expected a value");
        }
    }
    return v;
  }

  void parse_object(Value& v, std::size_t depth) {
    v.type = Type::Object;
    take();  // '{'
    skip_whitespace();
    if (!at_end() && peek() == '}') {
      take();
      return;
    }
    while (true) {
      skip_whitespace();
      if (at_end()) fail("unexpected end of input inside object");
      if (peek() == '}') fail("trailing comma before '}' is not allowed");
      if (peek() != '"') fail("expected a string key, found '" + printable(peek()) + "'");
      const SourcePos key_pos = here();
      std::string key = parse_string();
      skip_whitespace();
      if (at_end() || peek() != ':') fail("expected ':' after object key");
      take();
      skip_whitespace();
      Value member = parse_value(depth);
      v.keys.push_back(std::move(key));
      v.key_pos.push_back(key_pos);
      v.items.push_back(std::move(member));
      skip_whitespace();
      if (at_end()) fail("unexpected end of input inside object; expected ',' or '}'");
      const char c = peek();
      if (c == '}') {
        take();
        return;
      }
      if (c != ',') fail("expected ',' or '}', found '" + printable(c) + "'");
      take();
    }
  }

  void parse_array(Value& v, std::size_t depth) {
    v.type = Type::Array;
    take();  // '['
    skip_whitespace();
    if (!at_end() && peek() == ']') {
      take();
      return;
    }
    while (true) {
      skip_whitespace();
      if (!at_end() && peek() == ']') fail("trailing comma before ']' is not allowed");
      v.items.push_back(parse_value(depth));
      skip_whitespace();
      if (at_end()) fail("unexpected end of input inside array; expected ',' or ']'");
      const char c = peek();
      if (c == ']') {
        take();
        return;
      }
      if (c != ',') fail("expected ',' or ']', found '" + printable(c) + "'");
      take();
    }
  }

  std::uint32_t parse_hex4() {
    std::uint32_t value = 0;
    for (int k = 0; k < 4; ++k) {
      if (at_end()) fail("unexpected end of input in \\u escape");
      const char c = take();
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        fail("invalid hexadecimal digit '" + printable(c) + "' in \\u escape");
      }
    }
    return value;
  }

  std::string parse_string() {
    const SourcePos start = here();
    take();  // opening quote
    std::string out;
    while (true) {
      if (at_end()) fail_at("unterminated string", start);
      const char c = take();
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string must be escaped");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (at_end()) fail_at("unterminated string", start);
      const char e = take();
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          std::uint32_t cp = parse_hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (in_.substr(i_, 2) != "\\u") fail("high surrogate must be followed by a low surrogate escape");
            take();
            take();
            const std::uint32_t low = parse_hex4();
            if (low < 0xDC00 || low > 0xDFFF) fail("invalid low surrogate in \\u escape");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("unpaired low surrogate in \\u escape");
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("invalid escape sequence '\\" + printable(e) + "'");
      }
    }
  }

  static bool is_digit(char c) { return c >= '0' && c <= '9'; }

  void parse_number(Value& v) {
    const std::size_t start = i_;
    bool integer = true;
    if (peek() == '-') take();
    if (at_end() || !is_digit(peek())) fail("invalid number; expected a digit");
    if (peek() == '0') {
      take();
      if (!at_end() && is_digit(peek())) fail("leading zeros are not allowed in numbers");
    } else {
      while (!at_end() && is_digit(peek())) take();
    }
    if (!at_end() && peek() == '.') {
      integer = false;
      take();
      if (at_end() || !is_digit(peek())) fail("invalid number; expected a digit after '.'");
      while (!at_end() && is_digit(peek())) take();
    }
    if (!at_end() && (peek() == 'e' || peek() == 'E')) {
      integer = false;
      take();
      if (!at_end() && (peek() == '+' || peek() == '-')) take();
      if (at_end() || !is_digit(peek())) fail("invalid number; expected a digit in exponent");
      while (!at_end() && is_digit(peek())) take();
    }
    const std::string_view lexeme = in_.substr(start, i_ - start);
    double value = 0.0;
    auto [ptr, ec] = std::from_chars(lexeme.data(), lexeme.data() + lexeme.size(), value);
    if (ec == std::errc::result_out_of_range) {
      // Underflow to zero is harmless; overflow to infinity is not.
      bool has_nonzero_mantissa = false;
      for (const char c : lexeme) {
        if (c == 'e' || c == 'E') break;
        if (c >= '1' && c <= '9') has_nonzero_mantissa = true;
      }
      const auto e = lexeme.find_first_of("eE");
      const bool negative_exponent = e != std::string_view::npos && e + 1 < lexeme.size() && lexeme[e + 1] == '-';
      if (has_nonzero_mantissa && !negative_exponent) {
        fail_at("number " + std::string(lexeme) + " is out of the representable range", v.pos);
      }
      value = 0.0;
    } else if (ec != std::errc{} || ptr != lexeme.data() + lexeme.size()) {
      fail_at("invalid number '" + std::string(lexeme) + "'", v.pos);
    }
    v.type = Type::Number;
    v.number = value;
    v.number_is_integer = integer;
    v.text = std::string(lexeme);
  }
};

}  // namespace

ParseResult parse(std::string_view input) {
  ParseResult result;
  try {
    Parser parser(input);
    result.value = parser.parse_document();
  } catch (const Failure& failure) {
    result.error = failure.error;
  }
  return result;
}

std::string quote(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  out += '"';
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

std::string string_array(const std::vector<std::string>& values, std::string_view separator) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += separator;
    out += quote(values[i]);
  }
  return out + "]";
}

std::string format_number(double value) {
  char buf[64];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof buf, value);
  if (ec != std::errc{}) return "null";
  return std::string(buf, ptr);
}

}  // namespace aixray::json
