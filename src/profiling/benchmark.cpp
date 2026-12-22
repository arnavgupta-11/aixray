#include "aixray/benchmark.hpp"
#include "aixray/text.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>

#include "aixray/environment.hpp"
#include "aixray/execution.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest_writer.hpp"
#include "aixray/random.hpp"
#include "aixray/run_report.hpp"

namespace aixray {

namespace {

double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0;
  const double pos = p * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - static_cast<double>(lo));
}

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::int64_t peak_rss_kib() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
  return static_cast<std::int64_t>(usage.ru_maxrss);  // KiB on Linux
}

std::vector<HostTensor> prepare(const Workload& w) {
  std::vector<HostTensor> tensors;
  tensors.reserve(w.tensors.size());
  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    tensors.emplace_back(w.tensors[i]);
    if (role_of(w, i) == TensorRole::Input) fill_input(tensors.back(), w.seed);
  }
  return tensors;
}

}  // namespace

SampleStats summarize(std::vector<double> s) {
  SampleStats st;
  st.count = s.size();
  if (s.empty()) return st;
  std::sort(s.begin(), s.end());
  st.min = s.front();
  st.max = s.back();
  st.mean = std::accumulate(s.begin(), s.end(), 0.0) / static_cast<double>(s.size());
  st.median = percentile(s, 0.5);
  st.p10 = percentile(s, 0.1);
  st.p90 = percentile(s, 0.9);
  double sq = 0;
  for (const double x : s) sq += (x - st.mean) * (x - st.mean);
  st.stddev = s.size() > 1 ? std::sqrt(sq / static_cast<double>(s.size() - 1)) : 0.0;
  std::vector<double> dev;
  for (const double x : s) dev.push_back(std::fabs(x - st.median));
  std::sort(dev.begin(), dev.end());
  st.mad = percentile(dev, 0.5);
  st.cv = st.mean > 0 ? st.stddev / st.mean : 0.0;
  return st;
}

BenchmarkResult run_benchmark(const Workload& w, Backend& backend, const BenchmarkOptions& options) {
  BenchmarkResult r;
  r.backend = backend.capabilities().name;
  r.options = options;
  Diagnostics diag;
  validate_workload(w, &backend.capabilities(), diag);
  if (diag.has_errors()) {
    r.diagnostics = diag.items();
    return r;
  }

  auto failed = [&](const ExecutionStatus& s) {
    diag.report(codes::kExecutionFailed, "Backend '" + r.backend + "' failed during benchmarking" +
                                             (s.failed_operation.empty() ? "" : " in '" + s.failed_operation + "'") +
                                             ": " + s.message);
    r.diagnostics = diag.items();
    return r;
  };

  // Cold start: everything a first-time user of the workload pays.
  auto t0 = Clock::now();
  std::vector<HostTensor> tensors = prepare(w);
  if (auto s = backend.execute(w, tensors); !s.ok) return failed(s);
  r.cold_start_ms = ms_since(t0);
  for (const auto& t : tensors) r.tensor_bytes += static_cast<std::int64_t>(t.storage_bytes());

  for (int i = 0; i < options.warmup; ++i) {
    if (auto s = backend.execute(w, tensors); !s.ok) return failed(s);
  }
  for (int i = 0; i < options.iterations; ++i) {
    t0 = Clock::now();
    const ExecutionStatus s = backend.execute(w, tensors);
    r.execution_ms.push_back(ms_since(t0));
    if (!s.ok) return failed(s);
  }
  const int e2e = std::max(1, std::min(options.iterations, 30));
  for (int i = 0; i < e2e; ++i) {
    t0 = Clock::now();
    std::vector<HostTensor> fresh = prepare(w);
    const ExecutionStatus s = backend.execute(w, fresh);
    r.end_to_end_ms.push_back(ms_since(t0));
    if (!s.ok) return failed(s);
  }
  r.execution = summarize(r.execution_ms);
  r.end_to_end = summarize(r.end_to_end_ms);
  r.peak_rss_kib = peak_rss_kib();

  if (options.iterations < 10) {
    auto& d = diag.report(codes::kFewIterations, "Only " + std::to_string(options.iterations) +
                                                     " measured iterations; medians from fewer than 10 are unreliable");
    d.hint = "use --iterations=30 or more";
  }
  if (r.execution.cv > 0.10) {
    auto& d = diag.report(codes::kHighVariance, "Execution time varies by " + format_general(100 * r.execution.cv, 4) +
                                                    "% (coefficient of variation) across iterations");
    d.hint = "close other programs, pin the CPU frequency, or increase --iterations; compare medians, not means";
  }
  r.ok = true;
  r.diagnostics = diag.items();
  return r;
}

namespace {

std::string stats_json(const SampleStats& s) {
  return "{\"count\":" + std::to_string(s.count) + ",\"min\":" + json_value(s.min) + ",\"max\":" + json_value(s.max) +
         ",\"mean\":" + json_value(s.mean) + ",\"median\":" + json_value(s.median) +
         ",\"stddev\":" + json_value(s.stddev) + ",\"mad\":" + json_value(s.mad) + ",\"p10\":" + json_value(s.p10) +
         ",\"p90\":" + json_value(s.p90) + ",\"cv\":" + json_value(s.cv) + "}";
}

std::string samples_json(const std::vector<double>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) out += (i > 0 ? "," : "") + json_value(v[i]);
  return out + "]";
}

}  // namespace

std::string benchmark_json(const std::string& manifest_path, const Workload& w, const BenchmarkResult& r,
                           const std::string& reproduce) {
  std::string shapes;
  for (const auto& t : w.tensors)
    shapes += std::string(shapes.empty() ? "" : ",") +
              json::quote(t.id + " " + format_shape(t.shape) + " " + std::string(to_string(t.dtype)));
  std::string out = "{\"format\":\"aixray.benchmark.v1\"";
  out += ",\"manifest\":" + json::quote(manifest_path);
  out += std::string(",\"status\":") + (r.ok ? "\"ok\"" : "\"failed\"");
  out += ",\"workload\":{\"name\":" + json::quote(w.name) + ",\"seed\":" + std::to_string(w.seed) +
         ",\"fingerprint\":" + json::quote(workload_fingerprint(w)) + ",\"tensors\":[" + shapes + "]}";
  out += ",\"backend\":" + json::quote(r.backend);
  out += ",\"environment\":" + to_json(collect_environment());
  out += ",\"options\":{\"warmup\":" + std::to_string(r.options.warmup) +
         ",\"iterations\":" + std::to_string(r.options.iterations) + "}";
  out += ",\"diagnostics\":[";
  for (std::size_t i = 0; i < r.diagnostics.size(); ++i) out += (i > 0 ? "," : "") + to_json(r.diagnostics[i]);
  out += "]";
  if (r.ok) {
    out += ",\"timing_ms\":{\"cold_start\":" + json_value(r.cold_start_ms) + ",\"compilation\":null" +
           ",\"execution\":" + stats_json(r.execution) + ",\"end_to_end\":" + stats_json(r.end_to_end) + "}";
    out += ",\"samples_ms\":{\"execution\":" + samples_json(r.execution_ms) +
           ",\"end_to_end\":" + samples_json(r.end_to_end_ms) + "}";
    out += ",\"memory\":{\"tensor_bytes\":" + std::to_string(r.tensor_bytes) +
           ",\"peak_rss_kib\":" + std::to_string(r.peak_rss_kib) + "}";
  }
  out += ",\"reproduce\":" + json::quote(reproduce) + "}";
  return out;
}

std::string_view to_string(RegressionResult::Status status) {
  switch (status) {
    case RegressionResult::Status::NoChange: return "no-change";
    case RegressionResult::Status::Improvement: return "improvement";
    case RegressionResult::Status::PossibleRegression: return "possible-regression";
    case RegressionResult::Status::Regression: return "regression";
    case RegressionResult::Status::NotComparable: return "not-comparable";
  }
  return "unknown";
}

namespace {

std::optional<json::Value> load_benchmark(const std::filesystem::path& path, Diagnostics& diag) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream buffer;
  buffer << in.rdbuf();
  auto parsed = json::parse(buffer.str());
  const json::Value* format = (in && parsed.value) ? parsed.value->find("format") : nullptr;
  if (!parsed.value || format == nullptr || format->text != "aixray.benchmark.v1") {
    auto& d =
        diag.report(codes::kInvalidResultFile, "'" + path.string() + "' is not a readable aixray.benchmark.v1 file");
    d.hint = "write one with `aixray benchmark <manifest> --output=FILE`";
    return std::nullopt;
  }
  const json::Value* status = parsed.value->find("status");
  if (status == nullptr || status->text != "ok") {
    diag.report(codes::kInvalidResultFile, "'" + path.string() + "' records a failed benchmark");
    return std::nullopt;
  }
  return std::move(parsed.value);
}

const json::Value* path_of(const json::Value& v, std::initializer_list<std::string_view> keys) {
  const json::Value* cur = &v;
  for (const auto k : keys) {
    cur = cur->find(k);
    if (cur == nullptr) return nullptr;
  }
  return cur;
}

std::string text_at(const json::Value& v, std::initializer_list<std::string_view> keys) {
  const json::Value* x = path_of(v, keys);
  return x == nullptr ? "" : x->is(json::Type::String) ? x->text : x->text.empty() ? "" : x->text;
}

double number_at(const json::Value& v, std::initializer_list<std::string_view> keys) {
  const json::Value* x = path_of(v, keys);
  return x != nullptr && x->is(json::Type::Number) ? x->number : 0.0;
}

}  // namespace

RegressionResult compare_benchmark_files(const std::vector<std::filesystem::path>& baseline_paths,
                                         const std::vector<std::filesystem::path>& current_paths,
                                         const RegressionOptions& options) {
  RegressionResult r;
  Diagnostics diag;
  std::vector<json::Value> base, cur;
  for (const auto& p : baseline_paths) {
    if (auto v = load_benchmark(p, diag)) base.push_back(std::move(*v));
  }
  for (const auto& p : current_paths) {
    if (auto v = load_benchmark(p, diag)) cur.push_back(std::move(*v));
  }
  if (base.empty() || cur.empty() || diag.has_errors()) {
    r.diagnostics = diag.items();
    return r;
  }
  r.workload = text_at(cur.front(), {"workload", "name"});
  r.baseline_runs = static_cast<int>(base.size());
  r.current_runs = static_cast<int>(cur.size());

  const std::string fingerprint = text_at(base.front(), {"workload", "fingerprint"});
  for (const auto* side : {&base, &cur}) {
    for (const auto& doc : *side) {
      if (text_at(doc, {"workload", "fingerprint"}) == fingerprint) continue;
      auto& d = diag.report(codes::kWorkloadsDiffer, "The benchmark files measure different workloads (fingerprint " +
                                                         fingerprint + " vs " +
                                                         text_at(doc, {"workload", "fingerprint"}) + ")");
      d.hint = "benchmark the same manifest (same tensors and operations) for every file";
      r.diagnostics = diag.items();
      return r;
    }
  }

  struct Field {
    const char* label;
    std::initializer_list<std::string_view> keys;
  };
  const Field fields[] = {{"backend", {"backend"}},
                          {"compiler", {"environment", "compiler"}},
                          {"build type", {"environment", "build_type"}},
                          {"CPU", {"environment", "cpu_model"}},
                          {"OS", {"environment", "os"}},
                          {"AIXRay version", {"environment", "aixray_version"}}};
  for (const auto& f : fields) {
    const std::string a = text_at(base.front(), f.keys), b = text_at(cur.front(), f.keys);
    if (a == b) continue;
    r.condition_differences.push_back(std::string(f.label) + ": '" + a + "' -> '" + b + "'");
    auto& d = diag.report(codes::kConditionsDiffer, std::string("Measurement conditions differ: ") + f.label + " '" +
                                                        a + "' (baseline) vs '" + b + "' (current)");
    d.hint = "a timing difference may come from this change rather than from the code under test";
  }
  if (text_at(base.front(), {"workload", "seed"}) != text_at(cur.front(), {"workload", "seed"})) {
    r.condition_differences.push_back("input seed differs");
  }

  auto medians = [](const std::vector<json::Value>& side) {
    std::vector<double> m;
    for (const auto& d : side) m.push_back(number_at(d, {"timing_ms", "execution", "median"}));
    return m;
  };
  // Within-run standard error of one median: 1.2533 * sigma / sqrt(n), sigma ~ 1.4826 * MAD.
  auto within_se = [](const std::vector<json::Value>& side) {
    double worst = 0;
    for (const auto& d : side) {
      const double n = std::max(1.0, number_at(d, {"timing_ms", "execution", "count"}));
      worst = std::max(worst, 1.2533 * 1.4826 * number_at(d, {"timing_ms", "execution", "mad"}) / std::sqrt(n));
    }
    return worst;
  };
  const std::vector<double> mb = medians(base), mc = medians(cur);
  const SampleStats sb = summarize(mb), sc = summarize(mc);
  r.baseline_median_ms = sb.median;
  r.current_median_ms = sc.median;
  const double diff = r.current_median_ms - r.baseline_median_ms;
  r.change_percent = r.baseline_median_ms > 0 ? 100.0 * diff / r.baseline_median_ms : 0.0;
  const double within = std::sqrt(within_se(base) * within_se(base) + within_se(cur) * within_se(cur));
  const bool enough_runs = r.baseline_runs >= options.min_runs && r.current_runs >= options.min_runs;
  if (enough_runs) {
    const double between = std::sqrt(sb.stddev * sb.stddev / static_cast<double>(mb.size()) +
                                     sc.stddev * sc.stddev / static_cast<double>(mc.size()));
    r.noise_ms = options.noise_factor * std::max(between, within);
    r.method = "between-run: standard error of the run medians (" + std::to_string(r.baseline_runs) + " + " +
               std::to_string(r.current_runs) + " runs)";
  } else {
    r.noise_ms = options.noise_factor * within;
    r.method = "within-run only (" + std::to_string(r.baseline_runs) + " + " + std::to_string(r.current_runs) +
               " runs): a lower bound, because variation between runs is not measured";
  }
  r.significant = std::fabs(diff) > r.noise_ms;

  const std::string summary = "median " + format_general(r.baseline_median_ms, 4) + " ms -> " +
                              format_general(r.current_median_ms, 4) + " ms (" + (r.change_percent >= 0 ? "+" : "") +
                              format_general(r.change_percent, 4) + "%)";
  if (r.change_percent >= options.threshold_percent) {
    const bool definitive = r.significant && enough_runs;
    r.status = definitive ? RegressionResult::Status::Regression : RegressionResult::Status::PossibleRegression;
    std::string why = definitive     ? ", beyond the between-run noise of " + format_general(r.noise_ms, 4) + " ms"
                      : !enough_runs ? "; with fewer than " + std::to_string(options.min_runs) +
                                           " runs per side, run-to-run variation cannot be ruled out"
                                     : ", but within the between-run noise of " + format_general(r.noise_ms, 4) + " ms";
    auto& d = diag.report(definitive ? codes::kRegression : codes::kPossibleRegression, "Execution " + summary + why);
    d.expected = {"change < " + format_general(options.threshold_percent, 4) + "%"};
    d.received = {(r.change_percent >= 0 ? "+" : "") + format_general(r.change_percent, 4) + "%"};
    if (!enough_runs) {
      d.hint = "benchmark each version at least " + std::to_string(options.min_runs) +
               " times in separate processes and pass every file: --baseline=a1.json --baseline=a2.json ...";
    }
  } else if (r.change_percent <= -options.threshold_percent && r.significant && enough_runs) {
    r.status = RegressionResult::Status::Improvement;
    diag.report(codes::kImprovement, "Execution " + summary + ", beyond the between-run noise");
  } else {
    r.status = RegressionResult::Status::NoChange;
  }
  if (r.status == RegressionResult::Status::Regression || r.status == RegressionResult::Status::PossibleRegression) {
    r.recommendations = {"compare build configuration (build type, flags)", "compare compiler and runtime versions",
                         "check that input dimensions and dtypes are identical",
                         "check memory allocation (tensor bytes, peak RSS)",
                         // NOLINTNEXTLINE(bugprone-suspicious-missing-comma): one sentence split over two lines
                         "repeat both measurements under controlled conditions (idle machine, separate processes, "
                         "more iterations)"};
  }
  r.diagnostics = diag.items();
  return r;
}

std::string regression_json(const std::vector<std::string>& baseline, const std::vector<std::string>& current,
                            const RegressionOptions& o, const RegressionResult& r) {
  std::string out = "{\"format\":\"aixray.regression.v1\"";
  out += ",\"baseline\":" + json::string_array(baseline) + ",\"current\":" + json::string_array(current);
  out +=
      ",\"baseline_runs\":" + std::to_string(r.baseline_runs) + ",\"current_runs\":" + std::to_string(r.current_runs);
  out += ",\"method\":" + json::quote(r.method);
  out += ",\"status\":" + json::quote(to_string(r.status));
  out += ",\"workload\":" + json::quote(r.workload) + ",\"metric\":" + json::quote(r.metric);
  out += ",\"options\":{\"threshold_percent\":" + json_value(o.threshold_percent) +
         ",\"noise_factor\":" + json_value(o.noise_factor) + ",\"min_runs\":" + std::to_string(o.min_runs) + "}";
  out += ",\"baseline_median_ms\":" + json_value(r.baseline_median_ms) +
         ",\"current_median_ms\":" + json_value(r.current_median_ms);
  out += ",\"change_percent\":" + json_value(r.change_percent) + ",\"noise_ms\":" + json_value(r.noise_ms);
  out += std::string(",\"significant\":") + (r.significant ? "true" : "false");
  out += ",\"condition_differences\":" + json::string_array(r.condition_differences);
  out += ",\"recommendations\":" + json::string_array(r.recommendations);
  out += ",\"diagnostics\":[";
  for (std::size_t i = 0; i < r.diagnostics.size(); ++i) out += (i > 0 ? "," : "") + to_json(r.diagnostics[i]);
  std::string cmd = "aixray regression";
  for (const auto& b : baseline) cmd += " --baseline=" + b;
  for (const auto& c : current) cmd += " --current=" + c;
  out += "],\"reproduce\":" + json::quote(cmd) + "}";
  return out;
}

}  // namespace aixray
