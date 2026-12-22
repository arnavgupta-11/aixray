// Internal to the aixray executable: option parsing and helpers shared by
// the commands in src/cli/commands/. Not part of the public API.
#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "aixray/backend.hpp"
#include "aixray/diagnostics.hpp"
#include "aixray/manifest.hpp"
#include "aixray/workload.hpp"

namespace aixray::cli {

// Exit codes; see the comment at the top of main.cpp.
constexpr int kExitOk = 0;
constexpr int kExitFailed = 1;
constexpr int kExitUsage = 2;

// Prints the message and a pointer to `aixray help`; returns kExitUsage.
int usage_error(const std::string& message);

struct Options {
  bool has_file = false;  // a positional argument was given (it may be empty)
  std::string file;
  std::map<std::string, std::string> values;  // --name=value options, without the dashes
  std::set<std::string> flags;                // boolean options
  std::vector<std::string> plugins;
  std::map<std::string, std::vector<std::string>> multi;  // repeatable options

  bool has(const std::string& name) const { return values.contains(name); }
  std::string get(const std::string& name, const std::string& fallback = "") const {
    auto it = values.find(name);
    return it == values.end() ? fallback : it->second;
  }
  bool flag(const std::string& name) const { return flags.contains(name); }
};

extern const std::set<std::string> kBackendOptionNames;

std::optional<Options> parse_options(const std::vector<std::string_view>& args, std::string_view command,
                                     const std::set<std::string>& value_names, const std::set<std::string>& flag_names,
                                     bool needs_file, std::string& error);

// Option values must be the whole argument: no leading spaces, signs or
// trailing text. Tolerances and thresholds must also be finite, because an
// infinite tolerance would make every comparison pass.
std::optional<double> parse_double(const Options& o, const std::string& name, std::string& error);

// Returns the option's value, or `fallback` when it is absent. A value that
// is not a whole number in [min, max] sets `error` (callers check it) and also
// returns `fallback`. The default max is the largest int, because most counts
// end up in an int.
long long parse_int(const Options& o, const std::string& name, long long fallback, long long min, std::string& error,
                    long long max = std::numeric_limits<int>::max());

inline std::string pad(const std::string& s, std::size_t n) {
  return s.size() < n ? s + std::string(n - s.size(), ' ') : s;
}

std::string plural(std::size_t n, std::string_view word);

std::size_t count(const std::vector<Diagnostic>& ds, Severity s);

inline bool has_errors(const std::vector<Diagnostic>& ds) { return count(ds, Severity::Error) > 0; }

void print_diagnostics(const std::string& source, const std::vector<Diagnostic>& ds);

std::string diagnostics_json(const std::vector<Diagnostic>& ds);

bool write_file(const std::filesystem::path& path, const std::string& text);

int write_failed(const std::string& path);

std::string op_signature(const Operation& op);

std::string tensor_list(const Workload& w, const std::vector<std::string>& ids);

std::string init_brief(const InitSpec& spec);

// Builds the registry (with plugins) and creates backends, reporting
// AXR-401/410/411 as diagnostics.
class BackendFactoryContext {
 public:
  explicit BackendFactoryContext(const Options& o) : options_(o), registry_(BackendRegistry::with_builtin_backends()) {
    for (const auto& path : o.plugins) {
      try {
        registry_.load_plugin(path);
      } catch (const std::exception& e) {
        auto& d = diagnostics.report(codes::kPluginLoadFailed, e.what());
        d.hint = "build the plugin against the same AIXRay headers and compiler; see docs/backend-api.md";
      }
    }
  }

  // Backend options from --inject/--target/--magnitude/--delay-us.
  BackendOptions fault_options() const {
    BackendOptions b;
    if (options_.has("inject")) b["inject"] = options_.get("inject");
    if (options_.has("target")) b["target"] = options_.get("target");
    if (options_.has("magnitude")) b["magnitude"] = options_.get("magnitude");
    if (options_.has("delay-us")) b["delay_us"] = options_.get("delay-us");
    return b;
  }

  std::unique_ptr<Backend> create(const std::string& name, const BackendOptions& options) {
    try {
      auto backend = registry_.create(name, options);
      if (!backend) {
        auto& d = diagnostics.report(codes::kUnknownBackend, "No backend named '" + name + "' is available");
        d.expected = registry_.names();
        d.received = {name};
        d.hint = "run `aixray backends` to list them; load others with --plugin";
      }
      return backend;
    } catch (const std::exception& e) {
      auto& d = diagnostics.report(codes::kInvalidBackendOption, "Backend '" + name + "': " + e.what());
      d.hint = "fault-injection options (--inject, --target, --magnitude, --delay-us) apply to the mock backend";
      return nullptr;
    }
  }

  const BackendRegistry& registry() const { return registry_; }
  Diagnostics diagnostics;

 private:
  const Options& options_;
  BackendRegistry registry_;
};

// The single-backend name for validate/run/benchmark: --inject implies mock.
std::string single_backend_name(const Options& o, const char* fallback);

// Options to pass to the single backend: fault options only for mock/plugins.
BackendOptions options_for(const std::string& name, const BackendFactoryContext& ctx);

std::string backend_flags(const Options& o);

// One function per command; args exclude the command name.
int cmd_validate(const std::vector<std::string_view>& args);
int cmd_run(const std::vector<std::string_view>& args);
int cmd_compare(const std::vector<std::string_view>& args);
int cmd_fuzz(const std::vector<std::string_view>& args);
int cmd_benchmark(const std::vector<std::string_view>& args);
int cmd_regression(const std::vector<std::string_view>& args);
int cmd_report(const std::vector<std::string_view>& args);
int cmd_backends(const std::vector<std::string_view>& args);

}  // namespace aixray::cli
