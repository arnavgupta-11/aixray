#include <dlfcn.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "aixray/backend.hpp"
#include "aixray/plugin.hpp"

namespace aixray {

namespace {

template <typename Fn>
Fn symbol(void* handle, const char* name, const std::string& path) {
  dlerror();
  void* p = dlsym(handle, name);
  if (p == nullptr) throw std::runtime_error("plugin '" + path + "' does not export " + name);
  return reinterpret_cast<Fn>(p);
}

// Owns a backend created by a plugin, destroys it through the plugin, and
// keeps the library loaded for as long as the backend lives.
class PluginBackend final : public Backend {
 public:
  PluginBackend(Backend* inner, aixray_plugin_destroy_fn destroy, std::shared_ptr<void> handle)
      : inner_(inner), destroy_(destroy), handle_(std::move(handle)) {}
  ~PluginBackend() override { destroy_(inner_); }
  PluginBackend(const PluginBackend&) = delete;
  PluginBackend& operator=(const PluginBackend&) = delete;

  const BackendCapabilities& capabilities() const override { return inner_->capabilities(); }
  ExecutionStatus execute(const Workload& w, std::vector<HostTensor>& tensors) override {
    return inner_->execute(w, tensors);
  }

 private:
  Backend* inner_;
  aixray_plugin_destroy_fn destroy_;
  std::shared_ptr<void> handle_;
};

}  // namespace

std::string BackendRegistry::load_plugin(const std::string& path) {
  void* raw = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (raw == nullptr) {
    const char* err = dlerror();
    throw std::runtime_error("cannot load plugin '" + path + "': " + (err != nullptr ? err : "unknown error"));
  }
  std::shared_ptr<void> handle(raw, [](void* h) { dlclose(h); });

  const auto abi = symbol<aixray_plugin_abi_version_fn>(raw, "aixray_plugin_abi_version", path);
  const auto name_fn = symbol<aixray_plugin_name_fn>(raw, "aixray_plugin_name", path);
  const auto create = symbol<aixray_plugin_create_fn>(raw, "aixray_plugin_create", path);
  const auto destroy = symbol<aixray_plugin_destroy_fn>(raw, "aixray_plugin_destroy", path);

  if (abi() != kPluginAbiVersion) {
    throw std::runtime_error("plugin '" + path + "' was built for plugin ABI " + std::to_string(abi()) +
                             "; this AIXRay uses ABI " + std::to_string(kPluginAbiVersion));
  }
  const char* name = name_fn();
  if (name == nullptr || *name == '\0') throw std::runtime_error("plugin '" + path + "' reports an empty name");

  plugin_handles_.push_back(handle);
  add(name, [handle, create, destroy](const BackendOptions& options) {
    Backend* backend = create(&options);
    if (backend == nullptr) throw std::runtime_error("plugin returned no backend");
    return std::unique_ptr<Backend>(std::make_unique<PluginBackend>(backend, destroy, handle));
  });
  return name;
}

}  // namespace aixray
