// aixray backends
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

int cmd_backends(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(args, "backends", {}, {}, false, error);
  if (!o) return usage_error(error);
  BackendFactoryContext ctx(*o);
  std::string json_out = "{\"format\":\"aixray.backends.v1\",\"backends\":[";
  bool first = true;
  for (const auto& name : ctx.registry().names()) {
    auto backend = ctx.create(name, {});
    if (!backend) continue;
    const BackendCapabilities& c = backend->capabilities();
    if (o->get("format") == "json") {
      std::string ops;
      for (const auto& [op, dtypes] : c.operations) {
        std::vector<std::string> d;
        for (const DType x : dtypes) d.emplace_back(to_string(x));
        ops += (ops.empty() ? "" : ",") + json::quote(to_string(op)) + ":" + json::string_array(d);
      }
      json_out += std::string(first ? "" : ",") + "{\"name\":" + json::quote(c.name) +
                  ",\"kind\":" + json::quote(c.kind) + ",\"description\":" + json::quote(c.description) +
                  ",\"operations\":{" + ops + "}" + ",\"strided_tensors\":" + (c.strided_tensors ? "true" : "false") +
                  ",\"max_rank\":" + std::to_string(c.max_rank) +
                  ",\"max_tensor_bytes\":" + std::to_string(c.max_tensor_bytes) +
                  ",\"max_total_bytes\":" + std::to_string(c.max_total_bytes) +
                  ",\"deterministic\":" + (c.deterministic ? "true" : "false") + "}";
      first = false;
      continue;
    }
    std::cout << c.name << " (" << c.kind << ")\n  " << c.description << "\n";
    for (const auto& [op, dtypes] : c.operations) {
      std::string list;
      for (const DType d : dtypes) list += (list.empty() ? "" : ", ") + std::string(to_string(d));
      std::cout << "  " << pad(std::string(to_string(op)), 10) << list << "\n";
    }
    std::cout << "  layouts:   " << (c.strided_tensors ? "contiguous and strided" : "contiguous only") << "\n";
    std::cout << "  max rank:  " << c.max_rank << "\n";
    std::cout << "  limits:    " << (c.max_tensor_bytes >> 20) << " MiB per tensor, " << (c.max_total_bytes >> 20)
              << " MiB total\n";
    std::cout << "  deterministic: " << (c.deterministic ? "yes" : "no") << "\n\n";
  }
  if (o->get("format") == "json")
    std::cout << json_out << "],\"diagnostics\":" << diagnostics_json(ctx.diagnostics.items()) << "}\n";
  else
    print_diagnostics("backends", ctx.diagnostics.items());
  return ctx.diagnostics.has_errors() ? kExitFailed : kExitOk;
}

}  // namespace aixray::cli
