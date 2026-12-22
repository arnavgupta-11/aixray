#include "aixray/text.hpp"

#include <cstdio>

namespace aixray {

std::string single_quoted(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  out += '\'';
  out += text;
  out += '\'';
  return out;
}

std::string format_general(double value, int significant_digits) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "%.*g", significant_digits, value);
  return buf;
}

}  // namespace aixray
