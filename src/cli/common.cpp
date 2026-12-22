// Option parsing and helpers shared by the aixray commands.
#include <charconv>
#include <cmath>

#include "aixray/text.hpp"
#include "cli.hpp"

namespace aixray::cli {

int usage_error(const std::string& message) {
  std::cerr << "aixray: " << message << "\n(run `aixray help` for usage)\n";
  return kExitUsage;
}

const std::set<std::string> kBackendOptionNames{"inject", "target", "magnitude", "delay-us"};

std::optional<Options> parse_options(const std::vector<std::string_view>& args, std::string_view command,
                                     const std::set<std::string>& value_names, const std::set<std::string>& flag_names,
                                     bool needs_file, std::string& error) {
  Options o;
  std::set<std::string> values = value_names;
  values.insert({"format", "output", "plugin"});
  std::set<std::string> flags = flag_names;
  flags.insert("strict");
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg.starts_with("--")) {
      std::string name(arg.substr(2));
      std::optional<std::string> value;
      if (const auto eq = name.find('='); eq != std::string::npos) {
        value = name.substr(eq + 1);
        name = name.substr(0, eq);
      }
      if (flags.contains(name) && !value) {
        o.flags.insert(name);
      } else if (values.contains(name)) {
        if (!value) {
          if (i + 1 >= args.size()) {
            error = "--" + name + " requires a value";
            return std::nullopt;
          }
          value = std::string(args[++i]);
        }
        if (name == "plugin") {
          o.plugins.push_back(*value);
        } else if (name == "baseline" || name == "current") {
          o.multi[name].push_back(*value);
        } else {
          o.values[name] = *value;
        }
      } else {
        error = "unknown option '--" + name + "' for " + std::string(command);
        return std::nullopt;
      }
    } else if (o.has_file) {
      error = std::string(command) + " takes one file argument";
      return std::nullopt;
    } else {
      o.has_file = true;
      o.file = std::string(arg);
    }
  }
  if (needs_file && !o.has_file) {
    error = std::string(command) + " requires a file argument";
    return std::nullopt;
  }
  const std::string format = o.get("format", "text");
  if (format != "text" && format != "json" && !(command == "report" && format == "markdown")) {
    error = "--format must be text or json, got '" + format + "'";
    return std::nullopt;
  }
  return o;
}

// Option values must be the whole argument: no leading spaces, signs or
// trailing text. Tolerances and thresholds must also be finite, because an
// infinite tolerance would make every comparison pass.
std::optional<double> parse_double(const Options& o, const std::string& name, std::string& error) {
  if (!o.has(name)) return std::nullopt;
  const std::string text = o.get(name);
  const bool signed_text = !text.empty() && (text[0] == '-' || text[0] == '+');
  double v = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (!signed_text && ec == std::errc{} && end == text.data() + text.size() && std::isfinite(v) && v >= 0) return v;
  error = "--" + name + " must be a finite, non-negative number, got '" + text + "'";
  return std::nullopt;
}

long long parse_int(const Options& o, const std::string& name, long long fallback, long long min, std::string& error,
                    long long max) {
  if (!o.has(name)) return fallback;
  const std::string text = o.get(name);
  const bool signed_text = !text.empty() && (text[0] == '-' || text[0] == '+');
  long long v = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (!signed_text && ec == std::errc{} && end == text.data() + text.size() && v >= min && v <= max) return v;
  error = "--" + name + " must be a whole number from " + std::to_string(min) + " to " + std::to_string(max) +
          ", got '" + text + "'";
  return fallback;
}

std::string plural(std::size_t n, std::string_view word) {
  return std::to_string(n) + " " + std::string(word) + (n == 1 ? "" : "s");
}

std::size_t count(const std::vector<Diagnostic>& ds, Severity s) {
  std::size_t n = 0;
  for (const auto& d : ds) n += d.severity == s ? 1 : 0;
  return n;
}

void print_diagnostics(const std::string& source, const std::vector<Diagnostic>& ds) {
  for (const auto& d : ds) std::cout << format_text(d, source);
  if (!ds.empty()) std::cout << "\n";
}

std::string diagnostics_json(const std::vector<Diagnostic>& ds) {
  std::string out = "[";
  for (std::size_t i = 0; i < ds.size(); ++i) out += (i > 0 ? "," : "") + to_json(ds[i]);
  return out + "]";
}

bool write_file(const std::filesystem::path& path, const std::string& text) {
  std::error_code ec;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  return static_cast<bool>(out);
}

int write_failed(const std::string& path) {
  std::cerr << "aixray: cannot write '" << path << "'\n";
  return kExitUsage;
}

std::string op_signature(const Operation& op) {
  std::string s = std::string(to_string(op.type)) + "(";
  for (std::size_t i = 0; i < op.inputs.size(); ++i) s += (i > 0 ? ", " : "") + op.inputs[i];
  if (op.type == OpType::Softmax || op.type == OpType::LayerNorm) {
    s += "; axis=" + std::to_string(op.attributes.axis);
    if (op.type == OpType::LayerNorm) s += ", epsilon=" + json::format_number(op.attributes.epsilon);
  }
  s += ") -> ";
  for (std::size_t i = 0; i < op.outputs.size(); ++i) s += (i > 0 ? ", " : "") + op.outputs[i];
  return s;
}

std::string tensor_list(const Workload& w, const std::vector<std::string>& ids) {
  std::string s;
  for (const auto& id : ids) {
    const TensorDescriptor& t = *w.find_tensor(id);
    s += (s.empty() ? "" : ", ") + t.id + " " + format_shape(t.shape) + " " + std::string(to_string(t.dtype));
    if (t.layout == Layout::Strided) s += " strides=" + format_shape(t.strides);
  }
  return s.empty() ? "(none)" : s;
}

std::string init_brief(const InitSpec& spec) {
  switch (spec.kind) {
    case InitKind::Uniform:
      return "uniform(" + json::format_number(spec.low) + ", " + json::format_number(spec.high) + ")";
    case InitKind::Normal:
      return "normal(" + json::format_number(spec.mean) + ", " + json::format_number(spec.stddev) + ")";
    case InitKind::Constant: return "constant(" + json::format_number(spec.value) + ")";
  }
  return "?";
}

// The single-backend name for validate/run/benchmark: --inject implies mock.
std::string single_backend_name(const Options& o, const char* fallback) {
  if (o.has("backend")) return o.get("backend");
  return o.has("inject") ? "mock" : fallback;
}

// Options to pass to the single backend: fault options only for mock/plugins.
BackendOptions options_for(const std::string& name, const BackendFactoryContext& ctx) {
  return name == "cpu" || name == "cpu-fast" ? BackendOptions{} : ctx.fault_options();
}

std::string backend_flags(const Options& o) {
  std::string s;
  for (const char* key : {"inject", "target", "magnitude", "delay-us"}) {
    if (o.has(key)) s += " --" + std::string(key) + "=" + o.get(key);
  }
  for (const auto& p : o.plugins) s += " --plugin=" + p;
  return s;
}

}  // namespace aixray::cli
