// Small text helpers shared by diagnostics, reports and the CLI.
#pragma once

#include <string>
#include <string_view>

namespace aixray {

// 'text' — how diagnostics and reports name ids, types and backends.
std::string single_quoted(std::string_view text);

// printf %g with the given significant digits: compact numbers for messages.
std::string format_general(double value, int significant_digits = 6);

}  // namespace aixray
