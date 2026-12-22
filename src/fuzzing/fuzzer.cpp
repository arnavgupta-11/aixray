#include "aixray/fuzzing.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "aixray/execution.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/random.hpp"
#include "aixray/run_report.hpp"

namespace aixray {

std::string_view to_string(FuzzOutcome outcome) {
  switch (outcome) {
    case FuzzOutcome::Pass: return "pass";
    case FuzzOutcome::Fail: return "fail";
    case FuzzOutcome::Invalid: return "invalid";
    case FuzzOutcome::Error: return "error";
  }
  return "unknown";
}

std::optional<Workload> reparse(const Workload& w) {
  auto parsed = parse_manifest(to_manifest_json(w));
  if (!parsed.ok()) return std::nullopt;
  return std::move(*parsed.workload);
}

namespace {

constexpr std::array<std::int64_t, 17> kBoundarySizes{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65};
constexpr std::array<double, 10> kEdgeValues{0.0, -0.0, 1.0, -1.0, 1e-30, -1e-30, 1e-45, 65504.0, 1e10, 3e38};

// New strides for a resized tensor that keep its dimension order: contiguous
// stays row-major; a strided view keeps the order of its strides (so a
// transposed view stays transposed), packed without padding.
void restride(TensorDescriptor& t, const std::vector<std::int64_t>& old_strides) {
  if (t.layout == Layout::Contiguous) {
    t.strides = row_major_strides(t.shape);
    return;
  }
  std::vector<std::size_t> order(t.rank());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return old_strides[a] != old_strides[b] ? old_strides[a] < old_strides[b] : a > b;
  });
  t.strides.assign(t.rank(), 1);
  std::int64_t acc = 1;
  for (const std::size_t d : order) {
    t.strides[d] = acc;
    acc *= t.shape[d];
  }
}

// Applies a size mapping to every dimension of every tensor.
Workload remap_dims(const Workload& base, const std::map<std::int64_t, std::int64_t>& mapping) {
  Workload w = base;
  for (auto& t : w.tensors) {
    const std::vector<std::int64_t> old = t.strides;
    for (auto& d : t.shape) {
      if (auto it = mapping.find(d); it != mapping.end()) d = it->second;
    }
    restride(t, old);
  }
  return w;
}

std::vector<std::int64_t> distinct_dims(const Workload& w) {
  std::set<std::int64_t> dims;
  for (const auto& t : w.tensors) {
    for (const auto d : t.shape) {
      if (d > 1) dims.insert(d);
    }
  }
  return {dims.begin(), dims.end()};
}

bool within_limits(const Workload& w, std::int64_t max_elements) {
  return std::all_of(w.tensors.begin(), w.tensors.end(), [&](const TensorDescriptor& t) {
    const auto n = checked_element_count(t.shape);
    return n && *n <= max_elements;
  });
}

std::string fmt(double v) { return json::format_number(v); }

}  // namespace

Workload mutate_workload(const Workload& base, std::uint64_t case_seed, const FuzzOptions& options,
                         std::string& description) {
  Xoshiro256 rng(case_seed);
  auto pick = [&](std::size_t n) { return static_cast<std::size_t>(rng.next() % n); };
  Workload w = base;
  w.seed = case_seed;
  std::vector<std::string> parts{"seed " + std::to_string(case_seed)};

  if (options.vary_shapes) {
    std::int64_t limit = options.max_dim;
    for (int attempt = 0; attempt < 8; ++attempt) {
      std::map<std::int64_t, std::int64_t> mapping;
      std::string text;
      for (const std::int64_t d : distinct_dims(base)) {
        const double r = rng.uniform01();
        std::int64_t to = d;
        if (r < 0.2) {
          to = d;  // keep
        } else if (r < 0.75) {
          std::vector<std::int64_t> sizes;
          for (const auto s : kBoundarySizes) {
            if (s <= limit) sizes.push_back(s);
          }
          to = sizes.at(pick(sizes.size()));
        } else {
          to = 1 + static_cast<std::int64_t>(rng.next() % static_cast<std::uint64_t>(limit));
        }
        mapping[d] = to;
        if (to != d) text += (text.empty() ? "" : ", ") + std::to_string(d) + "->" + std::to_string(to);
      }
      Workload candidate = remap_dims(base, mapping);
      candidate.seed = w.seed;
      if (within_limits(candidate, options.max_elements)) {
        w = std::move(candidate);
        if (!text.empty()) parts.push_back("dims " + text);
        break;
      }
      limit = std::max<std::int64_t>(2, limit / 2);
    }
  }

  if (options.vary_values) {
    for (auto& t : w.tensors) {
      if (std::find(base.inputs.begin(), base.inputs.end(), t.id) == base.inputs.end()) continue;
      const double r = rng.uniform01();
      if (r < 0.15) {
        t.init = InitSpec{};
        t.init.kind = InitKind::Constant;
        t.init.value = kEdgeValues.at(pick(kEdgeValues.size()));
        t.init_declared = true;
        parts.push_back(t.id + "=constant(" + fmt(t.init.value) + ")");
      } else if (r < 0.35) {
        const double scale = std::pow(10.0, -6.0 + 12.0 * rng.uniform01());
        t.init = InitSpec{};
        t.init.low = -scale;
        t.init.high = scale;
        t.init_declared = true;
        parts.push_back(t.id + "=uniform(+-" + fmt(scale) + ")");
      } else if (r < 0.5) {
        // A large offset with a small spread probes cancellation.
        t.init = InitSpec{};
        t.init.kind = InitKind::Normal;
        t.init.mean = std::pow(10.0, -1.0 + 5.0 * rng.uniform01());
        t.init.stddev = std::max(1e-3, t.init.mean * 1e-3);
        t.init_declared = true;
        parts.push_back(t.id + "=normal(" + fmt(t.init.mean) + ", " + fmt(t.init.stddev) + ")");
      }
    }
  }

  description.clear();
  for (std::size_t i = 0; i < parts.size(); ++i) description += (i > 0 ? "; " : "") + parts[i];
  return w;
}

std::optional<Workload> prune_to(const Workload& w, const std::string& tensor_id) {
  std::unordered_map<std::string, std::size_t> producer;
  for (std::size_t i = 0; i < w.operations.size(); ++i) {
    for (const auto& out : w.operations[i].outputs) producer.emplace(out, i);
  }
  if (!producer.contains(tensor_id)) return std::nullopt;
  std::set<std::size_t> needed;
  std::vector<std::string> stack{tensor_id};
  while (!stack.empty()) {
    const std::string t = stack.back();
    stack.pop_back();
    auto it = producer.find(t);
    if (it == producer.end() || !needed.insert(it->second).second) continue;
    for (const auto& in : w.operations[it->second].inputs) stack.push_back(in);
  }
  Workload s = w;
  s.operations.clear();
  std::unordered_set<std::string> used;
  for (const std::size_t i : needed) {
    s.operations.push_back(w.operations[i]);
    for (const auto& id : w.operations[i].inputs) used.insert(id);
    for (const auto& id : w.operations[i].outputs) used.insert(id);
  }
  s.tensors.clear();
  for (const auto& t : w.tensors) {
    if (used.contains(t.id)) s.tensors.push_back(t);
  }
  s.outputs = {tensor_id};
  s.outputs_declared = true;
  return reparse(s);
}

MinimizeResult minimize_failure(const Workload& failing, const std::function<bool(const Workload&)>& still_fails,
                                int max_evaluations) {
  MinimizeResult result;
  result.workload = failing;
  auto attempt = [&](const std::optional<Workload>& candidate, const std::string& step) {
    if (!candidate || result.evaluations >= max_evaluations) return false;
    ++result.evaluations;
    if (!still_fails(*candidate)) return false;
    result.workload = *candidate;
    result.steps.push_back(step);
    return true;
  };

  bool progress = true;
  while (progress && result.evaluations < max_evaluations) {
    progress = false;

    // 1. Fewer operations: the smallest sub-graph that still fails.
    for (const std::size_t op : result.workload.execution_order) {
      if (result.workload.operations.size() <= 1) break;
      const Operation& o = result.workload.operations[op];
      auto sub = prune_to(result.workload, o.outputs.front());
      if (sub && sub->operations.size() < result.workload.operations.size() &&
          attempt(sub, "kept only the operations needed for '" + o.outputs.front() + "' (" +
                           std::to_string(sub->operations.size()) + " of " +
                           std::to_string(result.workload.operations.size()) + ")")) {
        progress = true;
        break;
      }
    }
    if (progress) continue;

    // 2. Smaller dimensions, largest first.
    auto dims = distinct_dims(result.workload);
    std::sort(dims.rbegin(), dims.rend());
    for (const std::int64_t d : dims) {
      std::set<std::int64_t> tries{1, 2, 3, d / 2, d - 1};
      for (const std::int64_t to : tries) {
        if (to < 1 || to >= d) continue;
        if (attempt(reparse(remap_dims(result.workload, {{d, to}})),
                    "dimension " + std::to_string(d) + " -> " + std::to_string(to))) {
          progress = true;
          break;
        }
      }
      if (progress) break;
    }
    if (progress) continue;

    // 3. Simpler input values: all ones, then the default uniform.
    for (const auto& id : result.workload.inputs) {
      const TensorDescriptor* t = result.workload.find_tensor(id);
      if (t == nullptr) continue;
      if (t->init_declared && t->init.kind == InitKind::Constant && t->init.value == 1.0) continue;
      Workload w = result.workload;
      for (auto& x : w.tensors) {
        if (x.id != id) continue;
        x.init = InitSpec{};
        x.init.kind = InitKind::Constant;
        x.init.value = 1.0;
        x.init_declared = true;
      }
      if (attempt(reparse(w), "input '" + id + "' set to all ones")) {
        progress = true;
        break;
      }
      if (t->init_declared) {
        Workload u = result.workload;
        for (auto& x : u.tensors) {
          if (x.id == id) {
            x.init = InitSpec{};
            x.init_declared = false;
          }
        }
        if (attempt(reparse(u), "input '" + id + "' reset to uniform(-1, 1)")) {
          progress = true;
          break;
        }
      }
    }
    if (progress) continue;

    // 4. Seed 0.
    if (result.workload.seed != 0) {
      Workload w = result.workload;
      w.seed = 0;
      progress = attempt(reparse(w), "seed -> 0");
    }
  }
  return result;
}

namespace {

std::vector<std::string> error_codes(const std::vector<Diagnostic>& diagnostics) {
  std::set<std::string> codes;
  for (const auto& d : diagnostics) {
    if (d.severity == Severity::Error) codes.insert(d.code);
  }
  return {codes.begin(), codes.end()};
}

// The failure "kind" a minimized case must keep.
std::string signature(const std::vector<std::string>& codes) {
  for (const char* c : {"AXR-406", "AXR-502", "AXR-501", "AXR-505"}) {
    if (std::find(codes.begin(), codes.end(), c) != codes.end()) return c;
  }
  return codes.empty() ? "" : codes.front();
}

struct Evaluation {
  FuzzOutcome outcome;
  std::vector<std::string> codes;
  std::string divergent;
};

Evaluation evaluate(const Workload& w, Backend& ref, Backend& cand, const FuzzOptions& options) {
  Diagnostics checks;
  validate_workload(w, &ref.capabilities(), checks);
  validate_workload(w, &cand.capabilities(), checks);
  if (checks.has_errors()) return {FuzzOutcome::Invalid, error_codes(checks.items()), ""};

  CompareOptions co;
  co.tolerance = options.tolerance;
  const ComparisonResult r = compare_backends(w, ref, cand, co);
  const auto codes = error_codes(r.diagnostics);
  if (r.pass()) return {FuzzOutcome::Pass, {}, ""};
  if (!r.executed) {
    const bool candidate_crashed = std::any_of(r.diagnostics.begin(), r.diagnostics.end(), [&](const Diagnostic& d) {
      return d.code == "AXR-406" && d.message.find("'" + cand.capabilities().name + "'") != std::string::npos;
    });
    return {candidate_crashed ? FuzzOutcome::Fail : FuzzOutcome::Error, codes, ""};
  }
  return {FuzzOutcome::Fail, codes, r.attribution.operation};
}

}  // namespace

FuzzReport run_fuzz(const Workload& base, Backend& ref, Backend& cand, const FuzzOptions& options) {
  const auto start = std::chrono::steady_clock::now();
  FuzzReport report;
  report.options = options;
  report.reference = ref.capabilities().name;
  report.candidate = cand.capabilities().name;

  for (int i = 0; i < options.cases; ++i) {
    std::uint64_t state = options.seed ^ (0x9e3779b97f4a7c15ull * static_cast<std::uint64_t>(i + 1));
    const std::uint64_t case_seed = splitmix64(state);
    FuzzCase c;
    c.index = i;
    c.case_seed = case_seed;
    Workload variant = mutate_workload(base, case_seed, options, c.mutation);
    auto valid = reparse(variant);
    Evaluation e;
    if (!valid) {
      Diagnostics d;
      auto parsed = parse_manifest(to_manifest_json(variant));
      e = {FuzzOutcome::Invalid, error_codes(parsed.diagnostics), ""};
    } else {
      e = evaluate(*valid, ref, cand, options);
      variant = std::move(*valid);
    }
    c.outcome = e.outcome;
    c.codes = e.codes;
    c.divergent_operation = e.divergent;
    switch (e.outcome) {
      case FuzzOutcome::Pass: ++report.passed; break;
      case FuzzOutcome::Invalid:
        ++report.invalid;
        for (const auto& code : e.codes) ++report.invalid_codes[code];
        break;
      case FuzzOutcome::Error: ++report.errors; break;
      case FuzzOutcome::Fail:
        ++report.failed;
        c.workload = std::move(variant);
        report.failures.push_back(std::move(c));
        break;
    }
  }

  if (options.minimize && !report.failures.empty()) {
    const FuzzCase& first = report.failures.front();
    const std::string want = signature(first.codes);
    auto still_fails = [&](const Workload& w) {
      const Evaluation e = evaluate(w, ref, cand, options);
      return e.outcome == FuzzOutcome::Fail && signature(e.codes) == want;
    };
    report.minimized = minimize_failure(first.workload, still_fails, options.max_minimize_evaluations);
  }
  report.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return report;
}

std::string fuzz_json(const std::string& manifest_path, const Workload& base, const FuzzReport& r,
                      const std::map<int, std::string>& saved, const std::string& reproduce) {
  auto strings = [](const std::vector<std::string>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i > 0 ? "," : "") + json::quote(v[i]);
    return s + "]";
  };
  auto saved_as = [&](int index) {
    auto it = saved.find(index);
    return it == saved.end() ? std::string("null") : json::quote(it->second);
  };
  std::string out = "{\"format\":\"aixray.fuzz.v1\"";
  out += ",\"manifest\":" + json::quote(manifest_path);
  out += std::string(",\"status\":") + (r.failed > 0 ? "\"fail\"" : r.errors > 0 ? "\"error\"" : "\"pass\"");
  out += ",\"workload\":{\"name\":" + json::quote(base.name) +
         ",\"fingerprint\":" + json::quote(workload_fingerprint(base)) + "}";
  out += ",\"reference\":" + json::quote(r.reference) + ",\"candidate\":" + json::quote(r.candidate);
  out += ",\"options\":{\"seed\":" + std::to_string(r.options.seed) + ",\"cases\":" + std::to_string(r.options.cases) +
         ",\"max_dim\":" + std::to_string(r.options.max_dim) +
         ",\"vary_shapes\":" + (r.options.vary_shapes ? "true" : "false") +
         ",\"vary_values\":" + (r.options.vary_values ? "true" : "false") + "}";
  out += ",\"summary\":{\"passed\":" + std::to_string(r.passed) + ",\"failed\":" + std::to_string(r.failed) +
         ",\"invalid\":" + std::to_string(r.invalid) + ",\"errors\":" + std::to_string(r.errors) +
         ",\"elapsed_ms\":" + json_value(r.elapsed_ms) + "}";
  out += ",\"invalid_codes\":{";
  bool first = true;
  for (const auto& [code, n] : r.invalid_codes) {
    out += std::string(first ? "" : ",") + json::quote(code) + ":" + std::to_string(n);
    first = false;
  }
  out += "},\"failures\":[";
  for (std::size_t i = 0; i < r.failures.size(); ++i) {
    const auto& c = r.failures[i];
    out += std::string(i > 0 ? "," : "") + "{\"index\":" + std::to_string(c.index) +
           ",\"case_seed\":" + std::to_string(c.case_seed) + ",\"mutation\":" + json::quote(c.mutation) +
           ",\"codes\":" + strings(c.codes) + ",\"divergent_operation\":" +
           (c.divergent_operation.empty() ? std::string("null") : json::quote(c.divergent_operation)) +
           ",\"saved_as\":" + saved_as(c.index) + "}";
  }
  out += "]";
  if (r.minimized) {
    const auto& m = *r.minimized;
    std::string dims;
    for (const auto& t : m.workload.tensors) dims += (dims.empty() ? "" : ", ") + t.id + " " + format_shape(t.shape);
    out += ",\"minimized\":{\"evaluations\":" + std::to_string(m.evaluations) + ",\"steps\":" + strings(m.steps) +
           ",\"operations\":" + std::to_string(m.workload.operations.size()) + ",\"tensors\":" + json::quote(dims) +
           ",\"saved_as\":" + saved_as(-1) + ",\"manifest\":" + json::quote(to_manifest_json(m.workload)) + "}";
  } else {
    out += ",\"minimized\":null";
  }
  out += ",\"reproduce\":" + json::quote(reproduce) + "}";
  return out;
}

}  // namespace aixray
