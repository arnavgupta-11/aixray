// aixray fuzz
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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

int cmd_fuzz(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "fuzz",
      [] {
        auto s = kBackendOptionNames;
        s.insert({"reference", "candidate", "cases", "seed", "max-dim", "atol", "rtol", "save-dir"});
        return s;
      }(),
      {"no-shapes", "no-values", "no-minimize"}, true, error);
  if (!o) return usage_error(error);
  FuzzOptions fo;
  const auto cases = parse_int(*o, "cases", 100, 1, error);
  const auto seed = parse_int(*o, "seed", 0, 0, error, std::numeric_limits<long long>::max());
  const auto max_dim = parse_int(*o, "max-dim", 32, 1, error, std::numeric_limits<long long>::max());
  const auto atol = parse_double(*o, "atol", error);
  const auto rtol = parse_double(*o, "rtol", error);
  if (!error.empty()) return usage_error(error);
  fo.cases = static_cast<int>(cases);
  fo.seed = static_cast<std::uint64_t>(seed);
  fo.max_dim = max_dim;
  fo.vary_shapes = !o->flag("no-shapes");
  fo.vary_values = !o->flag("no-values");
  fo.minimize = !o->flag("no-minimize");

  const std::string& source = o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  if (!manifest.ok() || !manifest.workload) {
    print_diagnostics(source, manifest.diagnostics);
    std::cout << source << ": not fuzzed (invalid manifest)\n";
    return kExitFailed;
  }
  const Workload& base = *manifest.workload;
  if (atol || rtol) {
    Tolerance t = base.tolerance;
    if (atol) t.atol = *atol;
    if (rtol) t.rtol = *rtol;
    fo.tolerance = t;
  }

  BackendFactoryContext ctx(*o);
  const std::string ref_name = o->get("reference", "cpu");
  const std::string cand_name = o->get("candidate", o->has("inject") ? "mock" : "cpu-fast");
  auto ref = ctx.create(ref_name, {});
  auto cand = ctx.create(cand_name, options_for(cand_name, ctx));
  if (!ref || !cand || ctx.diagnostics.has_errors()) {
    print_diagnostics(source, ctx.diagnostics.items());
    return kExitFailed;
  }

  std::string reproduce = "aixray fuzz " + source + " --reference=" + ref_name + " --candidate=" + cand_name +
                          backend_flags(*o) + " --cases=" + std::to_string(fo.cases) +
                          " --seed=" + std::to_string(fo.seed) + " --max-dim=" + std::to_string(fo.max_dim);
  if (!fo.vary_shapes) reproduce += " --no-shapes";
  if (!fo.vary_values) reproduce += " --no-values";

  const FuzzReport report = run_fuzz(base, *ref, *cand, fo);

  std::map<int, std::string> saved;
  if (o->has("save-dir")) {
    const std::filesystem::path dir = o->get("save-dir");
    for (std::size_t i = 0; i < report.failures.size() && i < 20; ++i) {
      char name[32];
      std::snprintf(name, sizeof name, "case-%04d.json", report.failures[i].index);
      if (!write_file(dir / name, to_manifest_json(report.failures[i].workload)))
        return write_failed((dir / name).string());
      saved[report.failures[i].index] = (dir / name).string();
    }
    if (report.minimized) {
      if (!write_file(dir / "minimized.json", to_manifest_json(report.minimized->workload)))
        return write_failed(dir.string());
      saved[-1] = (dir / "minimized.json").string();
    }
  }
  const std::string doc = fuzz_json(source, base, report, saved, reproduce);
  if (o->has("output") && !write_file(o->get("output"), doc + "\n")) return write_failed(o->get("output"));
  if (o->has("save-dir")) {
    const std::filesystem::path dir = o->get("save-dir");
    auto parsed = json::parse(doc);
    std::string err;
    write_file(dir / "fuzz.json", doc + "\n");
    if (parsed.value) write_file(dir / "report.md", markdown_report(*parsed.value, err).value_or(""));
  }
  const bool failed = report.failed > 0 || report.errors > 0;
  if (o->get("format") == "json") {
    std::cout << doc << "\n";
    return failed ? kExitFailed : kExitOk;
  }

  std::cout << source << ": " << (failed ? "FAIL" : "PASS") << "  " << fo.cases << " cases, reference '" << ref_name
            << "' vs candidate '" << cand_name << "', seed " << fo.seed << ", " << format_general(report.elapsed_ms)
            << " ms\n";
  std::cout << "  passed " << report.passed << ", failed " << report.failed << ", invalid " << report.invalid
            << ", errors " << report.errors << "\n";
  if (!report.invalid_codes.empty()) {
    std::cout << "  invalid configurations:";
    for (const auto& [code, n] : report.invalid_codes) std::cout << " " << code << " x" << n;
    std::cout << "\n";
  }
  for (std::size_t i = 0; i < report.failures.size() && i < 10; ++i) {
    const auto& c = report.failures[i];
    std::string codes;
    for (const auto& x : c.codes) codes += (codes.empty() ? "" : ",") + x;
    std::cout << "  case " << c.index << ": " << codes
              << (c.divergent_operation.empty() ? "" : " at '" + c.divergent_operation + "'") << "  [" << c.mutation
              << "]\n";
  }
  if (report.failures.size() > 10) std::cout << "  ... " << report.failures.size() - 10 << " more\n";
  if (report.minimized) {
    const auto& m = *report.minimized;
    std::cout << "  minimized case " << report.failures.front().index << " in " << m.evaluations << " evaluations to "
              << plural(m.workload.operations.size(), "operation") << ":\n";
    for (const auto& s : m.steps) std::cout << "    - " << s << "\n";
    std::cout << "    tensors: ";
    for (std::size_t i = 0; i < m.workload.tensors.size(); ++i) {
      std::cout << (i > 0 ? ", " : "") << m.workload.tensors[i].id << " " << format_shape(m.workload.tensors[i].shape);
    }
    std::cout << "\n";
  }
  if (!saved.empty()) std::cout << "  saved " << saved.size() << " manifest(s) to " << o->get("save-dir") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

}  // namespace aixray::cli
