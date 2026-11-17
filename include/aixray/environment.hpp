// Description of the build and machine, recorded with every run so results
// can be compared under known conditions.
#pragma once

#include <string>

namespace aixray {

struct Environment {
  std::string aixray_version;
  std::string compiler;
  std::string build_type;
  std::string cxx_standard;
  std::string os;            // e.g. "Linux 6.8.0 x86_64"
  std::string cpu_model;     // from /proc/cpuinfo when available
  unsigned hardware_threads = 0;
};

Environment collect_environment();

// One JSON object (no trailing newline).
std::string to_json(const Environment& environment);

}  // namespace aixray
