// aixray compare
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

namespace {

void print_comparison(const ComparisonResult& r, const Workload& w) {
  if (r.tensors.empty()) return;
  std::size_t width = 6;
  for (const auto& t : r.tensors) width = std::max(width, t.id.size());
  std::cout << "  " << pad("tensor", width) << "  " << pad("role", 12) << "  " << pad("result", 6) << "  "
            << pad("mismatches", 14) << "  " << pad("max abs err", 12) << "  " << pad("max rel err", 12)
            << "  worst (reference vs candidate)\n";
  for (const auto& t : r.tensors) {
    std::string worst = "-";
    if (!t.worst_index.empty())
      worst = format_shape(t.worst_index) + " " + format_general(t.worst_reference) + " vs " +
              format_general(t.worst_candidate);
    std::cout << "  " << pad(t.id, width) << "  " << pad(std::string(to_string(t.role)), 12) << "  "
              << pad(t.pass() ? "pass" : "FAIL", 6) << "  "
              << pad(std::to_string(t.mismatches + t.non_finite_mismatches) + "/" + std::to_string(t.count), 14) << "  "
              << pad(format_general(t.max_abs_error), 12) << "  " << pad(format_general(t.max_rel_error), 12) << "  "
              << worst << "\n";
  }
  const Attribution& a = r.attribution;
  if (a.status == Attribution::Status::Localized) {
    const Operation* op = nullptr;
    for (const auto& x : w.operations) {
      if (x.id == a.operation) op = &x;
    }
    std::cout << "\n  attribution: divergence starts at '" << a.operation << "'"
              << (op ? " (" + op_signature(*op) + ")" : "") << "\n";
  } else if (a.status == Attribution::Status::Unknown) {
    std::cout << "\n  attribution: unknown\n";
  }
  if (!a.facts.empty()) {
    std::cout << "  facts:\n";
    for (const auto& f : a.facts) std::cout << "    - " << f << "\n";
  }
  if (!a.hypotheses.empty()) {
    std::cout << "  possible causes (hypotheses, not verified):\n";
    for (const auto& h : a.hypotheses) std::cout << "    - " << h << "\n";
  }
}

}  // namespace

int cmd_compare(const std::vector<std::string_view>& args) {
  std::string error;
  auto o = parse_options(
      args, "compare",
      [] {
        auto s = kBackendOptionNames;
        s.insert(
            {"reference", "candidate", "atol", "rtol", "repeat", "reference-run", "candidate-run", "save-failure"});
        return s;
      }(),
      {}, true, error);
  if (!o) return usage_error(error);
  const auto atol = parse_double(*o, "atol", error);
  const auto rtol = parse_double(*o, "rtol", error);
  const auto repeat = parse_int(*o, "repeat", 1, 1, error);
  if (!error.empty()) return usage_error(error);
  const bool from_files = o->has("reference-run") || o->has("candidate-run");
  if (from_files && !(o->has("reference-run") && o->has("candidate-run"))) {
    return usage_error("--reference-run and --candidate-run must be given together");
  }

  const std::string& source = o->file;
  ValidationResult manifest = validate_workload_file(source, nullptr);
  ComparisonResult result;
  std::string reproduce = "aixray compare " + source;
  if (!manifest.ok() || !manifest.workload) {
    result.diagnostics = manifest.diagnostics;
  } else {
    const Workload& w = *manifest.workload;
    Tolerance tol = w.tolerance;
    if (atol) tol.atol = *atol;
    if (rtol) tol.rtol = *rtol;
    if (atol) reproduce += " --atol=" + o->get("atol");
    if (rtol) reproduce += " --rtol=" + o->get("rtol");
    if (from_files) {
      Diagnostics diag;
      std::string ref_name, cand_name;
      auto ref = load_run_tensors(o->get("reference-run"), w, diag, &ref_name);
      auto cand = load_run_tensors(o->get("candidate-run"), w, diag, &cand_name);
      if (ref && cand) {
        result = compare_tensors(w, *ref, *cand, tol);
      } else {
        result.diagnostics = diag.items();
      }
      result.reference_backend = ref_name.empty() ? "file" : ref_name;
      result.candidate_backend = cand_name.empty() ? "file" : cand_name;
      reproduce += " --reference-run=" + o->get("reference-run") + " --candidate-run=" + o->get("candidate-run");
    } else {
      BackendFactoryContext ctx(*o);
      const std::string ref_name = o->get("reference", "cpu");
      const std::string cand_name = o->get("candidate", o->has("inject") ? "mock" : "cpu-fast");
      auto ref = ctx.create(ref_name, {});
      auto cand = ctx.create(cand_name, options_for(cand_name, ctx));
      reproduce += " --reference=" + ref_name + " --candidate=" + cand_name + backend_flags(*o);
      if (repeat > 1) reproduce += " --repeat=" + std::to_string(repeat);
      if (ref && cand && !ctx.diagnostics.has_errors()) {
        CompareOptions co;
        co.tolerance = tol;
        co.repeat = static_cast<int>(repeat);
        result = compare_backends(w, *ref, *cand, co);
      } else {
        result.diagnostics = ctx.diagnostics.items();
      }
      result.reference_backend = ref_name;
      result.candidate_backend = cand_name;
    }
    result.tolerance = tol;
  }

  const bool failed = !result.pass() || (o->flag("strict") && count(result.diagnostics, Severity::Warning) > 0);
  const std::string doc = manifest.workload ? comparison_json(source, *manifest.workload, result, reproduce) : "";
  if (o->has("output") && manifest.workload && !write_file(o->get("output"), doc + "\n"))
    return write_failed(o->get("output"));

  std::vector<std::string> saved;
  if (o->has("save-failure") && failed && manifest.workload && result.executed) {
    const Workload& w = *manifest.workload;
    const std::filesystem::path dir =
        std::filesystem::path(o->get("save-failure")) / (w.name + "-seed" + std::to_string(w.seed));
    auto parsed = json::parse(doc);
    std::string err;
    const auto md = parsed.value ? markdown_report(*parsed.value, err) : std::nullopt;
    const std::string replay = "aixray compare " + (dir / "manifest.json").string() +
                               " --reference=" + result.reference_backend + " --candidate=" + result.candidate_backend +
                               backend_flags(*o);
    if (!write_file(dir / "manifest.json", to_manifest_json(w)) || !write_file(dir / "compare.json", doc + "\n") ||
        !write_file(dir / "report.md", md.value_or("")) ||
        !write_file(dir / "replay.sh", "#!/bin/sh\n" + replay + "\n")) {
      return write_failed(dir.string());
    }
    saved = {(dir / "manifest.json").string(), (dir / "compare.json").string(), (dir / "report.md").string(),
             (dir / "replay.sh").string()};
  }

  if (o->get("format") == "json") {
    std::cout << (doc.empty() ? "{\"format\":\"aixray.compare.v1\",\"status\":\"error\",\"diagnostics\":" +
                                    diagnostics_json(result.diagnostics) + "}"
                              : doc)
              << "\n";
    return failed ? kExitFailed : kExitOk;
  }

  print_diagnostics(source, result.diagnostics);
  if (!manifest.workload) {
    std::cout << source << ": not compared (invalid manifest)\n";
    return kExitFailed;
  }
  std::cout << source << ": "
            << (result.pass()     ? "PASS"
                : result.executed ? "FAIL"
                                  : "ERROR")
            << "  reference '" << result.reference_backend << "' vs candidate '" << result.candidate_backend
            << "'  (atol=" << json::format_number(result.tolerance.atol)
            << ", rtol=" << json::format_number(result.tolerance.rtol) << ")\n";
  print_comparison(result, *manifest.workload);
  if (!saved.empty()) {
    std::cout << "\n  saved failure:\n";
    for (const auto& s : saved) std::cout << "    " << s << "\n";
  }
  if (o->has("output")) std::cout << "  wrote:     " << o->get("output") << "\n";
  std::cout << "  reproduce: " << reproduce << "\n";
  return failed ? kExitFailed : kExitOk;
}

}  // namespace aixray::cli
