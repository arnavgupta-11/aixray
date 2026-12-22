#include "aixray/comparison.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

#include "aixray/environment.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/run_report.hpp"

namespace aixray {

bool values_match(double r, double c, const Tolerance& tol) {
  if (std::isnan(r) || std::isnan(c)) return std::isnan(r) && std::isnan(c);
  if (std::isinf(r) || std::isinf(c)) return r == c;
  return std::fabs(c - r) <= tol.atol + tol.rtol * std::fabs(r);
}

std::string_view to_string(Attribution::Status status) {
  switch (status) {
    case Attribution::Status::NoDivergence: return "no-divergence";
    case Attribution::Status::Localized: return "localized";
    case Attribution::Status::Unknown: return "unknown";
  }
  return "unknown";
}

bool ComparisonResult::pass() const {
  return executed && std::none_of(diagnostics.begin(), diagnostics.end(),
                                  [](const Diagnostic& d) { return d.severity == Severity::Error; });
}

namespace {

std::string squote(const std::string& s) { return "'" + s + "'"; }

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.6g", v);
  return buf;
}

std::vector<std::int64_t> unravel(std::int64_t flat, const std::vector<std::int64_t>& shape) {
  std::vector<std::int64_t> index(shape.size(), 0);
  for (std::size_t i = shape.size(); i-- > 0;) {
    index[i] = flat % shape[i];
    flat /= shape[i];
  }
  return index;
}

TensorComparison compare_one(const TensorDescriptor& desc, const HostTensor& ref, const HostTensor& cand,
                             const Tolerance& tol) {
  TensorComparison tc;
  tc.id = desc.id;
  const std::vector<double> r = ref.logical_values();
  const std::vector<double> c = cand.logical_values();
  tc.count = static_cast<std::int64_t>(r.size());
  double worst_ratio = -1.0;
  std::int64_t worst = -1;
  bool worst_is_non_finite = false;
  for (std::size_t i = 0; i < r.size(); ++i) {
    const bool finite = std::isfinite(r[i]) && std::isfinite(c[i]);
    if (finite) {
      const double abs = std::fabs(c[i] - r[i]);
      tc.max_abs_error = std::max(tc.max_abs_error, abs);
      if (r[i] != 0.0) tc.max_rel_error = std::max(tc.max_rel_error, abs / std::fabs(r[i]));
    }
    if (values_match(r[i], c[i], tol)) continue;
    if (!finite) {
      ++tc.non_finite_mismatches;
      if (!worst_is_non_finite) {
        worst_is_non_finite = true;
        worst = static_cast<std::int64_t>(i);
      }
      continue;
    }
    ++tc.mismatches;
    const double ratio = std::fabs(c[i] - r[i]) / (tol.atol + tol.rtol * std::fabs(r[i]) + 1e-300);
    if (!worst_is_non_finite && ratio > worst_ratio) {
      worst_ratio = ratio;
      worst = static_cast<std::int64_t>(i);
    }
  }
  if (worst >= 0) {
    tc.worst_index = unravel(worst, desc.shape);
    tc.worst_reference = r[static_cast<std::size_t>(worst)];
    tc.worst_candidate = c[static_cast<std::size_t>(worst)];
  }
  return tc;
}

std::vector<std::string> hypotheses_for(const Operation& op, const TensorComparison& out) {
  std::vector<std::string> h;
  if (out.non_finite_mismatches > 0) {
    h.emplace_back("NaN or infinity handling differs (overflow, division by zero, or NaN not propagated)");
  }
  if (out.mismatches + out.non_finite_mismatches == 1) {
    h.emplace_back("a single wrong element points to an indexing or boundary error rather than a precision issue");
  } else if (out.max_rel_error < 1e-2 && out.non_finite_mismatches == 0) {
    h.emplace_back(
        "small, widespread errors point to different arithmetic precision or summation order; "
        "check whether the tolerance fits the dtype");
  }
  switch (op.type) {
    case OpType::MatMul:
      h.emplace_back("matmul: accumulation precision or order (float vs double accumulator)");
      h.emplace_back("matmul: tail/remainder handling when K is not a multiple of the vector width");
      h.emplace_back("matmul: stride handling for transposed or padded operands");
      break;
    case OpType::Softmax:
      h.emplace_back("softmax: missing max-subtraction (exp overflow) or reduction along the wrong axis");
      break;
    case OpType::LayerNorm:
      h.emplace_back("layernorm: one-pass variance (cancellation when the mean is large relative to the spread)");
      h.emplace_back("layernorm: epsilon placement, sample vs population variance, or wrong axis");
      break;
    case OpType::Add:
    case OpType::Multiply:
      h.emplace_back(std::string(to_string(op.type)) + ": broadcasting or stride handling of an operand");
      break;
    case OpType::ReLU: h.emplace_back("relu: handling of NaN or negative zero"); break;
  }
  return h;
}

void attribute(const Workload& w, ComparisonResult& result, Diagnostics& diag) {
  std::unordered_map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < w.tensors.size(); ++i) index.emplace(w.tensors[i].id, i);

  std::size_t position = 0;
  for (const std::size_t op_index : w.execution_order) {
    ++position;
    const Operation& op = w.operations[op_index];
    const TensorComparison& out = result.tensors[index.at(op.outputs.front())];
    if (out.pass()) continue;

    Attribution& a = result.attribution;
    bool inputs_ok = true;
    for (const auto& in : op.inputs) inputs_ok = inputs_ok && result.tensors[index.at(in)].pass();
    const std::string path = "/operations/" + std::to_string(op_index);

    if (!inputs_ok) {
      a.status = Attribution::Status::Unknown;
      a.facts.push_back("operation " + squote(op.id) +
                        " is the first with a differing output, but some of its "
                        "inputs already differ");
      diag.report(codes::kDivergenceUnknown,
                  "Cannot localize the divergence: the inputs of the first divergent operation " + squote(op.id) +
                      " already differ between the runs",
                  path, op.source);
      return;
    }
    a.status = Attribution::Status::Localized;
    a.operation = op.id;
    std::string inputs;
    for (const auto& in : op.inputs) inputs += (inputs.empty() ? "" : ", ") + in;
    a.facts.push_back("operations before " + squote(op.id) + " in execution order (" + std::to_string(position - 1) +
                      ") produce results within tolerance");
    a.facts.push_back("the inputs of " + squote(op.id) + " (" + inputs + ") match the reference within tolerance");
    a.facts.push_back("its output " + squote(out.id) + " differs in " +
                      std::to_string(out.mismatches + out.non_finite_mismatches) + " of " + std::to_string(out.count) +
                      " elements");
    a.hypotheses = hypotheses_for(op, out);
    auto& d = diag.report(codes::kDivergenceLocalized,
                          "Divergence starts at operation " + squote(op.id) + " (" + std::string(to_string(op.type)) +
                              "): its inputs match the reference, its output does not",
                          path, op.source);
    d.hint = "inspect the candidate's " + std::string(to_string(op.type)) +
             " kernel for this input shape; see the report's hypotheses";
    return;
  }
}

}  // namespace

ComparisonResult compare_tensors(const Workload& w, const std::vector<HostTensor>& reference,
                                 const std::vector<HostTensor>& candidate, const Tolerance& tol) {
  ComparisonResult result;
  result.tolerance = tol;
  result.executed = true;
  Diagnostics diag;
  const std::string rule = "|candidate - reference| <= " + json::format_number(tol.atol) + " + " +
                           json::format_number(tol.rtol) + " * |reference|";

  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    TensorComparison tc = compare_one(w.tensors[i], reference[i], candidate[i], tol);
    tc.role = role_of(w, i);
    if (!tc.pass()) {
      const std::string path = "/tensors/" + std::to_string(i);
      const std::string where = format_shape(tc.worst_index);
      if (tc.role == TensorRole::Input) {
        auto& d =
            diag.report(codes::kInputsDiffer,
                        "Input " + squote(tc.id) + " differs between the runs, so their results are not comparable",
                        path, w.tensors[i].source);
        d.hint = "both runs must use the same manifest and seed";
      } else if (tc.non_finite_mismatches > 0) {
        auto& d = diag.report(codes::kNonFiniteMismatch,
                              std::string(to_string(tc.role)) + " " + squote(tc.id) + ": " +
                                  std::to_string(tc.non_finite_mismatches) + " of " + std::to_string(tc.count) +
                                  " elements are NaN/Inf in only one run; first at " + where + " (reference " +
                                  num(tc.worst_reference) + ", candidate " + num(tc.worst_candidate) + ")",
                              path, w.tensors[i].source);
        d.expected = {"same NaN/Inf positions as the reference"};
        d.received = {std::to_string(tc.non_finite_mismatches) + " differing non-finite elements"};
      } else {
        auto& d =
            diag.report(codes::kValueMismatch,
                        std::string(to_string(tc.role)) + " " + squote(tc.id) + ": " + std::to_string(tc.mismatches) +
                            " of " + std::to_string(tc.count) + " values outside tolerance; worst at " + where +
                            " (reference " + num(tc.worst_reference) + ", candidate " + num(tc.worst_candidate) + ")",
                        path, w.tensors[i].source);
        d.expected = {rule};
        d.received = {"max abs error " + num(tc.max_abs_error), "max rel error " + num(tc.max_rel_error)};
      }
    }
    result.tensors.push_back(std::move(tc));
  }
  attribute(w, result, diag);
  result.diagnostics = diag.items();
  return result;
}

namespace {

void append_unique(std::vector<Diagnostic>& into, const std::vector<Diagnostic>& from) {
  for (const auto& d : from) {
    const bool seen = std::any_of(into.begin(), into.end(), [&](const Diagnostic& e) {
      return e.code == d.code && e.path == d.path && e.message == d.message;
    });
    if (!seen) into.push_back(d);
  }
}

// Runs `backend` `repeat` times; reports AXR-505 if results differ.
std::optional<RunResult> repeated_run(const Workload& w, Backend& backend, int repeat, std::vector<Diagnostic>& diag) {
  std::optional<RunResult> first;
  for (int k = 0; k < std::max(1, repeat); ++k) {
    RunResult r = run_workload(w, backend);
    if (!r.ok()) {
      append_unique(diag, r.diagnostics);
      return std::nullopt;
    }
    if (!first) {
      append_unique(diag, r.diagnostics);  // warnings such as AXR-408
      first = std::move(r);
      continue;
    }
    for (std::size_t i = 0; i < w.tensors.size(); ++i) {
      if (compute_stats(first->tensors[i]).checksum == compute_stats(r.tensors[i]).checksum) continue;
      Diagnostics d;
      auto& x = d.report(codes::kNondeterministic,
                         "Backend '" + backend.capabilities().name + "' produced different values for " +
                             squote(w.tensors[i].id) + " on run " + std::to_string(k + 1) + " than on run 1",
                         "/tensors/" + std::to_string(i), w.tensors[i].source);
      x.hint = backend.capabilities().deterministic
                   ? "the backend declares itself deterministic; look for races, uninitialized memory or atomics"
                   : "the backend declares itself nondeterministic; compare with a tolerance instead of checksums";
      append_unique(diag, d.items());
      break;
    }
  }
  return first;
}

}  // namespace

ComparisonResult compare_backends(const Workload& w, Backend& reference, Backend& candidate,
                                  const CompareOptions& options) {
  const Tolerance tol = options.tolerance.value_or(w.tolerance);
  std::vector<Diagnostic> diag;
  auto ref = repeated_run(w, reference, options.repeat, diag);
  auto cand = repeated_run(w, candidate, options.repeat, diag);

  ComparisonResult result;
  if (ref && cand) {
    result = compare_tensors(w, ref->tensors, cand->tensors, tol);
    std::vector<Diagnostic> merged = diag;
    append_unique(merged, result.diagnostics);
    result.diagnostics = merged;
  } else {
    result.tolerance = tol;
    result.diagnostics = diag;
  }
  result.reference_backend = reference.capabilities().name;
  result.candidate_backend = candidate.capabilities().name;
  return result;
}

std::optional<std::vector<HostTensor>> load_run_tensors(const std::filesystem::path& path, const Workload& w,
                                                        Diagnostics& diag, std::string* backend_name) {
  const std::string where = path.string();
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    diag.report(codes::kInvalidResultFile, "Cannot read run file '" + where + "'");
    return std::nullopt;
  }
  std::stringstream buffer;
  buffer << in.rdbuf();
  auto parsed = json::parse(buffer.str());
  if (!parsed.value || !parsed.value->is(json::Type::Object)) {
    diag.report(codes::kInvalidResultFile,
                "'" + where + "' is not a JSON object" + (parsed.error ? ": " + parsed.error->message : std::string()));
    return std::nullopt;
  }
  const json::Value& doc = *parsed.value;
  const json::Value* format = doc.find("format");
  if (format == nullptr || format->text != kRunFormat) {
    auto& d = diag.report(codes::kInvalidResultFile, "'" + where + "' is not an " + std::string(kRunFormat) + " file");
    d.hint = "write one with `aixray run <manifest> --output=FILE`";
    return std::nullopt;
  }
  if (backend_name != nullptr) {
    const json::Value* b = doc.find("backend");
    *backend_name = b != nullptr && b->is(json::Type::String) ? b->text : "unknown";
  }
  const json::Value* tensors = doc.find("tensors");
  if (tensors == nullptr || !tensors->is(json::Type::Array) || tensors->items.empty()) {
    auto& d =
        diag.report(codes::kInvalidResultFile, "'" + where + "' holds no tensor values (the run did not complete)");
    d.hint = "check the run's diagnostics; only successful runs can be compared";
    return std::nullopt;
  }

  std::vector<HostTensor> out;
  for (const auto& t : w.tensors) {
    const json::Value* entry = nullptr;
    for (const auto& item : tensors->items) {
      const json::Value* id = item.find("id");
      if (id != nullptr && id->text == t.id) entry = &item;
    }
    const json::Value* values = entry != nullptr ? entry->find("values") : nullptr;
    const json::Value* dtype = entry != nullptr ? entry->find("dtype") : nullptr;
    std::vector<std::int64_t> shape;
    if (entry != nullptr && entry->find("shape") != nullptr) {
      for (const auto& dim : entry->find("shape")->items) shape.push_back(dim.as_int64().value_or(-1));
    }
    if (entry == nullptr || values == nullptr || shape != t.shape || dtype == nullptr ||
        dtype->text != to_string(t.dtype)) {
      auto& d = diag.report(codes::kRunsNotComparable, "Run file '" + where +
                                                           "' does not match the manifest for tensor '" + t.id + "'" +
                                                           (entry == nullptr    ? " (missing)"
                                                            : values == nullptr ? " (no values)"
                                                                                : " (shape or dtype differs)"));
      d.hint = "compare runs of the same manifest, written with `aixray run --output`";
      return std::nullopt;
    }
    std::vector<double> numbers;
    for (const auto& v : values->items) {
      if (v.is(json::Type::Number)) {
        numbers.push_back(v.number);
      } else if (v.is(json::Type::String) && v.text == "NaN") {
        numbers.push_back(std::nan(""));
      } else if (v.is(json::Type::String) && (v.text == "Infinity" || v.text == "-Infinity")) {
        numbers.push_back(v.text == "Infinity" ? INFINITY : -INFINITY);
      } else {
        diag.report(codes::kInvalidResultFile,
                    "Run file '" + where + "' has a non-numeric value in tensor '" + t.id + "'");
        return std::nullopt;
      }
    }
    TensorDescriptor desc = t;
    HostTensor host(desc);
    if (static_cast<std::int64_t>(numbers.size()) != host.element_count()) {
      diag.report(codes::kRunsNotComparable, "Run file '" + where + "' has " + std::to_string(numbers.size()) +
                                                 " values for tensor '" + t.id + "', expected " +
                                                 std::to_string(host.element_count()));
      return std::nullopt;
    }
    host.set_logical_values(numbers);
    out.push_back(std::move(host));
  }
  return out;
}

std::string comparison_json(const std::string& manifest_path, const Workload& w, const ComparisonResult& r,
                            const std::string& reproduce) {
  auto list = [](const std::vector<std::string>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i > 0 ? "," : "") + json::quote(v[i]);
    return s + "]";
  };
  std::string out = "{\"format\":\"aixray.compare.v1\"";
  out += ",\"manifest\":" + json::quote(manifest_path);
  out += std::string(",\"status\":") + (r.pass() ? "\"pass\"" : r.executed ? "\"fail\"" : "\"error\"");
  out += ",\"workload\":{\"name\":" + json::quote(w.name) + ",\"seed\":" + std::to_string(w.seed) +
         ",\"fingerprint\":" + json::quote(workload_fingerprint(w)) + "}";
  out += ",\"reference\":" + json::quote(r.reference_backend);
  out += ",\"candidate\":" + json::quote(r.candidate_backend);
  out += ",\"tolerance\":{\"atol\":" + json_value(r.tolerance.atol) + ",\"rtol\":" + json_value(r.tolerance.rtol) + "}";
  out += ",\"environment\":" + to_json(collect_environment());
  out += ",\"attribution\":{\"status\":" + json::quote(to_string(r.attribution.status));
  out += ",\"operation\":" +
         (r.attribution.operation.empty() ? std::string("null") : json::quote(r.attribution.operation));
  out += ",\"facts\":" + list(r.attribution.facts) + ",\"hypotheses\":" + list(r.attribution.hypotheses) + "}";
  out += ",\"diagnostics\":[";
  for (std::size_t i = 0; i < r.diagnostics.size(); ++i) out += (i > 0 ? "," : "") + to_json(r.diagnostics[i]);
  out += "],\"tensors\":[";
  for (std::size_t i = 0; i < r.tensors.size(); ++i) {
    const auto& t = r.tensors[i];
    std::string index = "[";
    for (std::size_t k = 0; k < t.worst_index.size(); ++k)
      index += (k > 0 ? "," : "") + std::to_string(t.worst_index[k]);
    index += "]";
    out += std::string(i > 0 ? "," : "") + "{\"id\":" + json::quote(t.id) +
           ",\"role\":" + json::quote(to_string(t.role)) + ",\"pass\":" + (t.pass() ? "true" : "false") +
           ",\"count\":" + std::to_string(t.count) + ",\"mismatches\":" + std::to_string(t.mismatches) +
           ",\"non_finite_mismatches\":" + std::to_string(t.non_finite_mismatches) +
           ",\"max_abs_error\":" + json_value(t.max_abs_error) + ",\"max_rel_error\":" + json_value(t.max_rel_error);
    if (!t.worst_index.empty()) {
      out += ",\"worst\":{\"index\":" + index + ",\"reference\":" + json_value(t.worst_reference) +
             ",\"candidate\":" + json_value(t.worst_candidate) + "}";
    }
    out += "}";
  }
  out += "],\"reproduce\":" + json::quote(reproduce) + "}";
  return out;
}

}  // namespace aixray
