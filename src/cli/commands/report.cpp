// aixray report
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "../cli.hpp"
#include "aixray/backend.hpp"
#include "aixray/benchmark.hpp"
#include "aixray/comparison.hpp"
#include "aixray/execution.hpp"
#include "aixray/fuzzing.hpp"
#include "aixray/manifest.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/report.hpp"
#include "aixray/run_report.hpp"
#include "aixray/text.hpp"

namespace aixray::cli {

int cmd_report(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "report", {}, {}, true, error);
  if (!o) return usage_error(error);
  const std::string format = o->get("format", "markdown");
  std::ifstream in(o->file, std::ios::binary);
  if (!in) {
    std::cerr << "aixray: cannot read '" << o->file << "'\n";
    return kExitFailed;
  }
  std::stringstream buffer;
  buffer << in.rdbuf();
  auto parsed = json::parse(buffer.str());
  if (!parsed.value) {
    std::cerr << "aixray: '" << o->file
              << "' is not valid JSON: " << (parsed.error ? parsed.error->message : std::string("unknown error"))
              << "\n";
    return kExitFailed;
  }
  std::string text;
  if (format == "json") {
    text = buffer.str();
  } else {
    auto md = markdown_report(*parsed.value, error);
    if (!md) {
      std::cerr << "aixray: " << o->file << ": " << error << "\n";
      return kExitFailed;
    }
    text = *md;
  }
  if (o->has("output")) {
    if (!write_file(o->get("output"), text)) return write_failed(o->get("output"));
    std::cout << "wrote " << o->get("output") << "\n";
  } else {
    std::cout << text;
  }
  return kExitOk;
}

}  // namespace aixray::cli
