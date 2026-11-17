// Backend plugin interface.
//
// A plugin is a shared library that exports these C functions. AIXRay loads
// it only when asked explicitly (`--plugin=path.so`). The library runs in the
// AIXRay process with its privileges, so load only code you trust.
//
// Plugins exchange C++ objects (Backend, Workload, HostTensor) with AIXRay, so
// they must be built against the same AIXRay headers and with the same
// compiler and standard library. kPluginAbiVersion changes whenever those
// types change incompatibly.
//
// Minimal plugin:
//
//   #include "aixray/plugin.hpp"
//   class MyBackend final : public aixray::Backend { ... };
//   AIXRAY_PLUGIN_EXPORT int aixray_plugin_abi_version() { return aixray::kPluginAbiVersion; }
//   AIXRAY_PLUGIN_EXPORT const char* aixray_plugin_name() { return "mybackend"; }
//   AIXRAY_PLUGIN_EXPORT aixray::Backend* aixray_plugin_create(const aixray::BackendOptions* options) {
//     return new MyBackend(*options);   // may throw std::invalid_argument for bad options
//   }
//   AIXRAY_PLUGIN_EXPORT void aixray_plugin_destroy(aixray::Backend* backend) { delete backend; }
#pragma once

#include "aixray/backend.hpp"

#define AIXRAY_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))

extern "C" {
using aixray_plugin_abi_version_fn = int (*)();
using aixray_plugin_name_fn = const char* (*)();
using aixray_plugin_create_fn = aixray::Backend* (*)(const aixray::BackendOptions*);
using aixray_plugin_destroy_fn = void (*)(aixray::Backend*);
}
