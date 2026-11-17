#include "aixray/environment.hpp"

#include <fstream>
#include <thread>

#include "aixray/json.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif

#ifndef AIXRAY_VERSION
#define AIXRAY_VERSION "unknown"
#endif
#ifndef AIXRAY_BUILD_TYPE
#define AIXRAY_BUILD_TYPE "unknown"
#endif

namespace aixray {

namespace {

std::string compiler_name() {
#if defined(__clang__)
  return "clang " __clang_version__;
#elif defined(__GNUC__)
  return "gcc " __VERSION__;
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

std::string os_name() {
#if defined(__unix__) || defined(__APPLE__)
  utsname info{};
  if (uname(&info) == 0) {
    return std::string(info.sysname) + " " + info.release + " " + info.machine;
  }
#endif
  return "unknown";
}

std::string cpu_model() {
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (line.rfind("model name", 0) == 0) {
      const auto colon = line.find(':');
      if (colon != std::string::npos) {
        const auto start = line.find_first_not_of(' ', colon + 1);
        return start == std::string::npos ? "" : line.substr(start);
      }
    }
  }
  return "unknown";
}

}  // namespace

Environment collect_environment() {
  Environment env;
  env.aixray_version = AIXRAY_VERSION;
  env.compiler = compiler_name();
  env.build_type = AIXRAY_BUILD_TYPE;
  env.cxx_standard = std::to_string(__cplusplus);
  env.os = os_name();
  env.cpu_model = cpu_model();
  env.hardware_threads = std::thread::hardware_concurrency();
  return env;
}

std::string to_json(const Environment& env) {
  std::string out = "{";
  out += "\"aixray_version\":" + json::quote(env.aixray_version);
  out += ",\"compiler\":" + json::quote(env.compiler);
  out += ",\"build_type\":" + json::quote(env.build_type);
  out += ",\"cxx_standard\":" + json::quote(env.cxx_standard);
  out += ",\"os\":" + json::quote(env.os);
  out += ",\"cpu_model\":" + json::quote(env.cpu_model);
  out += ",\"hardware_threads\":" + std::to_string(env.hardware_threads);
  out += "}";
  return out;
}

}  // namespace aixray
