#include "aixray/report.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string_view>
#include <vector>

namespace aixray {

namespace {

using json::Type;
using json::Value;

const Value* at(const Value& v, std::initializer_list<std::string_view> keys) {
  const Value* cur = &v;
  for (const auto k : keys) {
    if (cur == nullptr) return nullptr;
    cur = cur->find(k);
  }
  return cur;
}

std::string str(const Value* v, const std::string& fallback = "—") {
  if (v == nullptr || v->is(Type::Null)) return fallback;
  if (v->is(Type::String)) return v->text;
  if (v->is(Type::Number)) {
    if (v->number_is_integer) return v->text;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", v->number);
    return buf;
  }
  if (v->is(Type::Bool)) return v->boolean ? "yes" : "no";
  return fallback;
}

std::string str(const Value& doc, std::initializer_list<std::string_view> keys, const std::string& fallback = "—") {
  return str(at(doc, keys), fallback);
}

// Escapes table-breaking characters in a cell.
std::string cell(std::string s) {
  std::string out;
  for (const char c : s) {
    if (c == '|') {
      out += "\\|";
    } else if (c == '\n') {
      out += ' ';
    } else {
      out += c;
    }
  }
  return out;
}

std::string status_badge(const std::string& status) {
  if (status == "ok" || status == "pass" || status == "no-change" || status == "improvement") return "**" + status + "** ✅";
  if (status == "possible-regression") return "**" + status + "** ⚠️";
  return "**" + status + "** ❌";
}

class Builder {
 public:
  void h1(const std::string& s) { out_ += "# " + s + "\n\n"; }
  void h2(const std::string& s) { out_ += "## " + s + "\n\n"; }
  void p(const std::string& s) { out_ += s + "\n\n"; }
  void bullet(const std::string& s) { out_ += "- " + s + "\n"; }
  void end_list() { out_ += "\n"; }
  void table(const std::vector<std::string>& header, const std::vector<std::vector<std::string>>& rows) {
    std::string line = "|", rule = "|";
    for (const auto& h : header) {
      line += " " + cell(h) + " |";
      rule += " --- |";
    }
    out_ += line + "\n" + rule + "\n";
    for (const auto& row : rows) {
      line = "|";
      for (const auto& c : row) line += " " + cell(c) + " |";
      out_ += line + "\n";
    }
    out_ += "\n";
  }
  void code(const std::string& s, const std::string& lang = "bash") { out_ += "```" + lang + "\n" + s + "\n```\n\n"; }
  std::string take() { return std::move(out_); }

 private:
  std::string out_;
};

void environment(Builder& b, const Value& doc) {
  const Value* env = doc.find("environment");
  if (env == nullptr) return;
  b.h2("Environment");
  b.table({"Property", "Value"}, {{"AIXRay", str(*env, {"aixray_version"})},
                                  {"Compiler", str(*env, {"compiler"})},
                                  {"Build type", str(*env, {"build_type"})},
                                  {"OS", str(*env, {"os"})},
                                  {"CPU", str(*env, {"cpu_model"})},
                                  {"Hardware threads", str(*env, {"hardware_threads"})}});
}

// Lists diagnostics; returns how many were errors or warnings.
int diagnostics(Builder& b, const Value& doc, const std::string& heading) {
  const Value* list = doc.find("diagnostics");
  b.h2(heading);
  if (list == nullptr || list->items.empty()) {
    b.p("None. No errors or warnings were reported.");
    return 0;
  }
  std::vector<std::vector<std::string>> rows;
  int serious = 0;
  for (const auto& d : list->items) {
    const std::string sev = str(d, {"severity"});
    serious += sev == "error" || sev == "warning" ? 1 : 0;
    std::string where = str(d, {"path"}, "");
    if (const Value* line = d.find("line"); line != nullptr && line->is(Type::Number)) where += " (line " + line->text + ")";
    rows.push_back({"`" + str(d, {"code"}) + "`", sev, str(d, {"message"}), where.empty() ? "—" : where});
  }
  b.table({"Code", "Severity", "Finding", "Location"}, rows);
  for (const auto& d : list->items) {
    const std::string hint = str(d, {"hint"}, "");
    if (!hint.empty()) b.bullet("`" + str(d, {"code"}) + "` hint: " + hint);
  }
  b.end_list();
  return serious;
}

void reproduce(Builder& b, const Value& doc) {
  b.h2("Reproduction");
  b.p("Run this from the repository root with the same AIXRay build. Inputs are generated from the seed, so the "
      "command reproduces the same values.");
  b.code(str(doc, {"reproduce"}, "aixray run " + str(doc, {"manifest"})));
}

void hypotheses(Builder& b, const std::vector<std::string>& items, const std::string& when_none) {
  b.h2("Possible causes (hypotheses)");
  if (items.empty()) {
    b.p(when_none);
    return;
  }
  b.p("These are **not verified**. They are candidate explanations consistent with the evidence above, listed "
      "for investigation.");
  for (const auto& h : items) b.bullet(h);
  b.end_list();
}

std::vector<std::string> strings(const Value* list) {
  std::vector<std::string> out;
  if (list == nullptr) return out;
  for (const auto& v : list->items) out.push_back(str(&v));
  return out;
}

std::string render_run(const Value& doc) {
  Builder b;
  const std::string name = str(doc, {"workload", "name"});
  b.h1("AIXRay run report: " + name);
  b.p("Status: " + status_badge(str(doc, {"status"})) + " · backend `" + str(doc, {"backend"}) + "` · seed " +
      str(doc, {"workload", "seed"}));
  b.h2("Summary");
  b.p("Manifest `" + str(doc, {"manifest"}) + "` ran once on backend `" + str(doc, {"backend"}) + "`. Execution took " +
      str(doc, {"timing_ms", "execution"}) + " ms (a single run, not a benchmark).");
  environment(b, doc);
  b.h2("Results");
  std::vector<std::vector<std::string>> rows;
  if (const Value* tensors = doc.find("tensors")) {
    for (const auto& t : tensors->items) {
      std::string shape;
      for (const auto& d : t.find("shape")->items) shape += (shape.empty() ? "" : ", ") + d.text;
      rows.push_back({"`" + str(t, {"id"}) + "`", str(t, {"role"}), "[" + shape + "] " + str(t, {"dtype"}),
                      str(t, {"stats", "min"}), str(t, {"stats", "max"}), str(t, {"stats", "mean"}),
                      str(t, {"stats", "nan"}) + " / " + str(t, {"stats", "inf"}), "`" + str(t, {"stats", "checksum"}) + "`"});
    }
  }
  if (rows.empty()) {
    b.p("No results: the workload did not execute. See the anomalies below.");
  } else {
    b.table({"Tensor", "Role", "Shape", "Min", "Max", "Mean", "NaN / Inf", "Checksum"}, rows);
    b.p("Checksums are FNV-1a hashes of the raw element bytes; equal checksums mean bit-identical values.");
  }
  const int serious = diagnostics(b, doc, "Detected anomalies");
  hypotheses(b, {}, serious == 0 ? "Nothing to explain: no anomalies were detected."
                                 : "AIXRay does not infer causes for run-level findings; the diagnostics above state "
                                   "what was observed. Cause: unknown.");
  reproduce(b, doc);
  return b.take();
}

std::string render_compare(const Value& doc) {
  Builder b;
  const std::string name = str(doc, {"workload", "name"});
  b.h1("AIXRay differential test: " + name);
  b.p("Status: " + status_badge(str(doc, {"status"})) + " · reference `" + str(doc, {"reference"}) +
      "` · candidate `" + str(doc, {"candidate"}) + "` · seed " + str(doc, {"workload", "seed"}));
  b.h2("Summary");
  int failing = 0, total = 0;
  if (const Value* t = doc.find("tensors")) {
    for (const auto& x : t->items) {
      ++total;
      failing += x.find("pass") != nullptr && !x.find("pass")->boolean ? 1 : 0;
    }
  }
  const std::string attr = str(doc, {"attribution", "status"});
  std::string summary = "Compared " + std::to_string(total) + " tensors with tolerance atol=" +
                        str(doc, {"tolerance", "atol"}) + ", rtol=" + str(doc, {"tolerance", "rtol"}) +
                        " (|candidate − reference| ≤ atol + rtol·|reference|). " + std::to_string(failing) +
                        " differ beyond tolerance.";
  if (attr == "localized") summary += " The divergence starts at operation `" + str(doc, {"attribution", "operation"}) + "`.";
  if (attr == "unknown") summary += " The first divergent operation could not be identified.";
  if (total == 0) summary = "No comparison: at least one backend did not run the workload. See the anomalies below.";
  b.p(summary);
  environment(b, doc);
  if (total > 0) {
    b.h2("Results");
    std::vector<std::vector<std::string>> rows;
    for (const auto& t : doc.find("tensors")->items) {
      std::string worst = "—";
      if (const Value* w = t.find("worst")) {
        std::string idx;
        for (const auto& i : w->find("index")->items) idx += (idx.empty() ? "" : ", ") + i.text;
        worst = "[" + idx + "]: " + str(*w, {"reference"}) + " vs " + str(*w, {"candidate"});
      }
      const bool pass = t.find("pass") != nullptr && t.find("pass")->boolean;
      rows.push_back({"`" + str(t, {"id"}) + "`", str(t, {"role"}), pass ? "pass" : "**fail**",
                      str(t, {"mismatches"}) + " + " + str(t, {"non_finite_mismatches"}) + " / " + str(t, {"count"}),
                      str(t, {"max_abs_error"}), str(t, {"max_rel_error"}), worst});
    }
    b.table({"Tensor", "Role", "Result", "Mismatches (finite + non-finite) / total", "Max abs error", "Max rel error",
             "Worst element: reference vs candidate"},
            rows);
  }
  diagnostics(b, doc, "Detected anomalies");
  b.h2("Evidence (facts)");
  const auto facts = strings(at(doc, {"attribution", "facts"}));
  if (facts.empty()) {
    b.p(attr == "no-divergence" && total > 0 ? "All compared tensors agree within tolerance."
                                             : "No attribution evidence was collected.");
  } else {
    for (const auto& f : facts) b.bullet(f);
    b.end_list();
  }
  hypotheses(b, strings(at(doc, {"attribution", "hypotheses"})),
             attr == "no-divergence" ? "Nothing to explain: the candidate matches the reference."
                                     : "Unknown. The evidence does not point to a specific cause.");
  reproduce(b, doc);
  return b.take();
}

std::string render_fuzz(const Value& doc) {
  Builder b;
  b.h1("AIXRay fuzzing report: " + str(doc, {"workload", "name"}));
  b.p("Status: " + status_badge(str(doc, {"status"})) + " · reference `" + str(doc, {"reference"}) + "` · candidate `" +
      str(doc, {"candidate"}) + "` · fuzz seed " + str(doc, {"options", "seed"}));
  b.h2("Summary");
  b.p(str(doc, {"options", "cases"}) + " generated cases in " + str(doc, {"summary", "elapsed_ms"}) + " ms: " +
      str(doc, {"summary", "passed"}) + " passed, " + str(doc, {"summary", "failed"}) + " failed, " +
      str(doc, {"summary", "invalid"}) + " invalid (rejected by validation before running), " +
      str(doc, {"summary", "errors"}) + " errors. The same command with the same seed generates the same cases.");
  if (const Value* inv = doc.find("invalid_codes"); inv != nullptr && !inv->keys.empty()) {
    b.h2("Invalid configurations");
    std::vector<std::vector<std::string>> rows;
    for (std::size_t i = 0; i < inv->keys.size(); ++i) rows.push_back({"`" + inv->keys[i] + "`", inv->items[i].text});
    b.table({"Code", "Cases"}, rows);
  }
  b.h2("Failures");
  const Value* failures = doc.find("failures");
  if (failures == nullptr || failures->items.empty()) {
    b.p("No failing case was found.");
  } else {
    std::vector<std::vector<std::string>> rows;
    for (const auto& f : failures->items) {
      std::string codes;
      for (const auto& c : f.find("codes")->items) codes += (codes.empty() ? "" : ", ") + c.text;
      rows.push_back({str(f, {"index"}), str(f, {"mutation"}), codes, str(f, {"divergent_operation"}), str(f, {"saved_as"})});
    }
    b.table({"Case", "Mutation", "Codes", "First divergent operation", "Saved as"}, rows);
  }
  if (const Value* m = doc.find("minimized"); m != nullptr && m->is(Type::Object)) {
    b.h2("Minimized reproducer");
    b.p("The first failure was reduced in " + str(*m, {"evaluations"}) + " evaluations to " + str(*m, {"operations"}) +
        " operation(s) with tensors " + str(*m, {"tensors"}) + ". Every step below was kept only because the case "
        "still failed the same way.");
    for (const auto& s : strings(m->find("steps"))) b.bullet(s);
    b.end_list();
    b.code(str(*m, {"manifest"}), "json");
  }
  hypotheses(b, {}, "The fuzzer reports where failures occur, not why. Run `aixray compare` on a saved case for "
                    "attribution evidence and hypotheses. Cause: unknown.");
  reproduce(b, doc);
  return b.take();
}

std::string render_benchmark(const Value& doc) {
  Builder b;
  b.h1("AIXRay benchmark: " + str(doc, {"workload", "name"}));
  b.p("Status: " + status_badge(str(doc, {"status"})) + " · backend `" + str(doc, {"backend"}) + "` · " +
      str(doc, {"options", "warmup"}) + " warm-up + " + str(doc, {"options", "iterations"}) + " measured iterations");
  b.h2("Summary");
  b.p("Median execution time " + str(doc, {"timing_ms", "execution", "median"}) + " ms (p10 " +
      str(doc, {"timing_ms", "execution", "p10"}) + ", p90 " + str(doc, {"timing_ms", "execution", "p90"}) +
      ", coefficient of variation " + str(doc, {"timing_ms", "execution", "cv"}) + ").");
  b.h2("Workload");
  b.p("Fingerprint `" + str(doc, {"workload", "fingerprint"}) + "`, seed " + str(doc, {"workload", "seed"}) + ".");
  for (const auto& t : strings(at(doc, {"workload", "tensors"}))) b.bullet("`" + t + "`");
  b.end_list();
  environment(b, doc);
  if (str(doc, {"status"}) == "ok") {
    b.h2("Results");
    std::vector<std::vector<std::string>> rows;
    for (const char* metric : {"execution", "end_to_end"}) {
      rows.push_back({metric, str(doc, {"timing_ms", metric, "count"}), str(doc, {"timing_ms", metric, "median"}),
                      str(doc, {"timing_ms", metric, "mean"}), str(doc, {"timing_ms", metric, "min"}),
                      str(doc, {"timing_ms", metric, "max"}), str(doc, {"timing_ms", metric, "mad"}),
                      str(doc, {"timing_ms", metric, "cv"})});
    }
    b.table({"Metric (ms)", "Samples", "Median", "Mean", "Min", "Max", "MAD", "CV"}, rows);
    b.table({"Measurement", "Value"}, {{"Cold start (allocation + inputs + first run)", str(doc, {"timing_ms", "cold_start"}) + " ms"},
                                       {"Compilation", "not applicable for this backend"},
                                       {"Tensor storage", str(doc, {"memory", "tensor_bytes"}) + " bytes"},
                                       {"Peak RSS", str(doc, {"memory", "peak_rss_kib"}) + " KiB"}});
  }
  diagnostics(b, doc, "Detected anomalies");
  b.h2("Methodology");
  b.p("Warm-up runs are executed and discarded. Execution time covers the backend's execute call only; end-to-end "
      "adds tensor allocation and input generation. Compare medians, not means, and never compare measurements "
      "taken under different conditions without noting the differences.");
  reproduce(b, doc);
  return b.take();
}

std::string render_regression(const Value& doc) {
  Builder b;
  b.h1("AIXRay performance regression check: " + str(doc, {"workload"}));
  b.p("Status: " + status_badge(str(doc, {"status"})));
  b.h2("Summary");
  b.table({"", "Value"}, {{"Baseline median", str(doc, {"baseline_median_ms"}) + " ms (" + str(doc, {"baseline_runs"}) + " run(s))"},
                         {"Current median", str(doc, {"current_median_ms"}) + " ms (" + str(doc, {"current_runs"}) + " run(s))"},
                         {"Change", str(doc, {"change_percent"}) + " %"},
                         {"Threshold", str(doc, {"options", "threshold_percent"}) + " %"},
                         {"Noise bound", str(doc, {"noise_ms"}) + " ms (" + str(doc, {"options", "noise_factor"}) +
                                             " × combined standard error of the medians)"},
                         {"Beyond noise", str(doc, {"significant"})},
                         {"Noise estimate", str(doc, {"method"})}});
  b.p("A **regression** needs a change above the threshold, beyond the noise bound, *and* at least " +
      str(doc, {"options", "min_runs"}) + " independent runs per side, because timings shift between processes in "
      "ways a single run cannot measure. Anything less is reported as a **possible regression**: repeat the "
      "measurements before acting on it.");
  b.h2("Measurement conditions (facts)");
  const auto diffs = strings(doc.find("condition_differences"));
  if (diffs.empty()) {
    b.p("Backend, compiler, build type, CPU, OS and AIXRay version are identical in both measurements.");
  } else {
    for (const auto& d : diffs) b.bullet(d);
    b.end_list();
  }
  diagnostics(b, doc, "Detected anomalies");
  const auto recs = strings(doc.find("recommendations"));
  b.h2("Further investigation recommended");
  if (recs.empty()) {
    b.p("None.");
  } else {
    for (const auto& r : recs) b.bullet(r);
    b.end_list();
  }
  hypotheses(b, {}, diffs.empty() ? "Unknown. Conditions match, so the change is attributable to the code or data under "
                                    "test, but AIXRay cannot tell which part."
                                  : "Unknown. Conditions differ (above), and any of those differences may explain the change.");
  reproduce(b, doc);
  return b.take();
}

}  // namespace

std::optional<std::string> markdown_report(const json::Value& doc, std::string& error) {
  const json::Value* format = doc.find("format");
  const std::string f = format != nullptr ? format->text : "";
  if (f == "aixray.run.v1") return render_run(doc);
  if (f == "aixray.compare.v1") return render_compare(doc);
  if (f == "aixray.fuzz.v1") return render_fuzz(doc);
  if (f == "aixray.benchmark.v1") return render_benchmark(doc);
  if (f == "aixray.regression.v1") return render_regression(doc);
  error = f.empty() ? "the document has no \"format\" field; is it an AIXRay result file?"
                    : "unsupported format '" + f + "'";
  return std::nullopt;
}

}  // namespace aixray
