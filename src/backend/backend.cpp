#include "aixray/backend.hpp"
#include "aixray/text.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace aixray {

bool BackendCapabilities::supports(OpType type) const {
  return std::any_of(operations.begin(), operations.end(), [type](const auto& entry) { return entry.first == type; });
}

bool BackendCapabilities::supports(OpType type, DType dtype) const {
  const auto dtypes = dtypes_for(type);
  return std::find(dtypes.begin(), dtypes.end(), dtype) != dtypes.end();
}

std::vector<DType> BackendCapabilities::dtypes_for(OpType type) const {
  for (const auto& [op, dtypes] : operations) {
    if (op == type) return dtypes;
  }
  return {};
}

BackendRegistry BackendRegistry::with_builtin_backends() {
  BackendRegistry registry;
  auto no_options = [](const BackendOptions& options, const char* name) {
    if (!options.empty()) {
      throw std::invalid_argument(std::string("backend '") + name + "' takes no options, got '" +
                                  options.begin()->first + "'");
    }
  };
  registry.add("cpu", [no_options](const BackendOptions& o) {
    no_options(o, "cpu");
    return make_cpu_backend();
  });
  registry.add("cpu-fast", [no_options](const BackendOptions& o) {
    no_options(o, "cpu-fast");
    return make_cpu_fast_backend();
  });
  registry.add("mock", [](const BackendOptions& o) { return make_mock_backend(o); });
  return registry;
}

void BackendRegistry::add(std::string name, BackendFactory factory) {
  for (auto& entry : entries_) {
    if (entry.first == name) {
      entry.second = std::move(factory);
      return;
    }
  }
  entries_.emplace_back(std::move(name), std::move(factory));
}

std::unique_ptr<Backend> BackendRegistry::create(std::string_view name, const BackendOptions& options) const {
  for (const auto& [entry_name, factory] : entries_) {
    if (entry_name == name) return factory(options);
  }
  return nullptr;
}

std::vector<std::string> BackendRegistry::names() const {
  std::vector<std::string> out;
  for (const auto& entry : entries_) out.push_back(entry.first);
  return out;
}

namespace {

std::vector<std::string> dtype_list(const std::vector<DType>& dtypes) {
  std::vector<std::string> out;
  for (const DType d : dtypes) out.emplace_back(to_string(d));
  return out;
}

std::int64_t storage_bytes(const TensorDescriptor& t) {
  return checked_storage_extent(t.shape, t.strides).value_or(0) * static_cast<std::int64_t>(element_size(t.dtype));
}

}  // namespace

void check_backend_support(const Workload& w, const BackendCapabilities& caps, Diagnostics& diag) {
  const std::string backend = single_quoted(caps.name);

  if (!w.required_backends.empty() &&
      std::find(w.required_backends.begin(), w.required_backends.end(), caps.name) == w.required_backends.end()) {
    auto& d =
        diag.report(codes::kBackendNotAllowed,
                    "Workload " + single_quoted(w.name) + " does not list backend " + backend + " in its requirements",
                    "/requirements/backends");
    d.expected = w.required_backends;
    d.received = {caps.name};
  }

  for (std::size_t i = 0; i < w.operations.size(); ++i) {
    const Operation& op = w.operations[i];
    const std::string path = "/operations/" + std::to_string(i);
    if (!caps.supports(op.type)) {
      auto& d = diag.report(codes::kOpNotSupportedByBackend,
                            "Backend " + backend + " does not implement operation type " +
                                single_quoted(to_string(op.type)) + " (operation " + single_quoted(op.id) + ")",
                            path, op.source);
      d.received = {std::string(to_string(op.type))};
      continue;
    }
    const DType dtype = w.find_tensor(op.outputs.front())->dtype;
    if (!caps.supports(op.type, dtype)) {
      auto& d = diag.report(codes::kDTypeNotSupportedByBackend,
                            "Backend " + backend + " does not implement " + single_quoted(to_string(op.type)) +
                                " for " + std::string(to_string(dtype)) + " (operation " + single_quoted(op.id) + ")",
                            path, op.source);
      d.expected = dtype_list(caps.dtypes_for(op.type));
      d.received = {std::string(to_string(dtype))};
    }
  }

  std::int64_t total = 0;
  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    const TensorDescriptor& t = w.tensors[i];
    const std::string path = "/tensors/" + std::to_string(i);
    if (t.rank() > caps.max_rank) {
      auto& d = diag.report(codes::kRankNotSupportedByBackend,
                            "Tensor " + single_quoted(t.id) + " has rank " + std::to_string(t.rank()) + "; backend " +
                                backend + " supports up to " + std::to_string(caps.max_rank),
                            path, t.source);
      d.expected = {"rank <= " + std::to_string(caps.max_rank)};
      d.received = {std::to_string(t.rank())};
    }
    if (!caps.strided_tensors && !is_row_major(t.shape, t.strides)) {
      auto& d =
          diag.report(codes::kLayoutNotSupportedByBackend,
                      "Backend " + backend + " requires contiguous tensors, but " + single_quoted(t.id) + " is strided",
                      path, t.source);
      d.expected = {"contiguous (row-major) memory", "strides " + format_shape(row_major_strides(t.shape))};
      d.received = {"non-contiguous memory", "strides " + format_shape(t.strides)};
      d.hint = "check tensor strides and backend layout requirements, or use a backend that supports strided tensors";
    }
    const std::int64_t bytes = storage_bytes(t);
    if (caps.max_tensor_bytes > 0 && bytes > caps.max_tensor_bytes) {
      auto& d = diag.report(codes::kMemoryLimit,
                            "Tensor " + single_quoted(t.id) + " needs " + std::to_string(bytes) + " bytes; backend " +
                                backend + " allows " + std::to_string(caps.max_tensor_bytes) + " per tensor",
                            path, t.source);
      d.expected = {"<= " + std::to_string(caps.max_tensor_bytes) + " bytes"};
      d.received = {std::to_string(bytes) + " bytes"};
    }
    total = bytes > INT64_MAX - total ? INT64_MAX : total + bytes;
  }
  if (caps.max_total_bytes > 0 && total > caps.max_total_bytes) {
    auto& d = diag.report(codes::kMemoryLimit,
                          "Workload tensors need " + std::to_string(total) + " bytes in total; backend " + backend +
                              " allows " + std::to_string(caps.max_total_bytes),
                          "/tensors");
    d.expected = {"<= " + std::to_string(caps.max_total_bytes) + " bytes"};
    d.received = {std::to_string(total) + " bytes"};
  }
}

}  // namespace aixray
