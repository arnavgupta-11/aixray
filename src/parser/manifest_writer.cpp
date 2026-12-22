#include "aixray/manifest_writer.hpp"

#include <cstdio>

#include "aixray/json.hpp"
#include "aixray/random.hpp"

namespace aixray {

namespace {

std::string ints(const std::vector<std::int64_t>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) out += (i > 0 ? ", " : "") + std::to_string(v[i]);
  return out + "]";
}

std::string strings(const std::vector<std::string>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) out += (i > 0 ? ", " : "") + json::quote(v[i]);
  return out + "]";
}

std::string init_json(const InitSpec& s) {
  switch (s.kind) {
    case InitKind::Uniform:
      return "{\"distribution\": \"uniform\", \"low\": " + json::format_number(s.low) +
             ", \"high\": " + json::format_number(s.high) + "}";
    case InitKind::Normal:
      return "{\"distribution\": \"normal\", \"mean\": " + json::format_number(s.mean) +
             ", \"std\": " + json::format_number(s.stddev) + "}";
    case InitKind::Constant: return "{\"distribution\": \"constant\", \"value\": " + json::format_number(s.value) + "}";
  }
  return "{}";
}

std::string tensor_json(const TensorDescriptor& t) {
  std::string out = "{\"id\": " + json::quote(t.id) + ", \"shape\": " + ints(t.shape) +
                    ", \"dtype\": " + json::quote(to_string(t.dtype));
  if (t.layout == Layout::Strided) out += ", \"layout\": \"strided\", \"strides\": " + ints(t.strides);
  if (t.init_declared) out += ", \"init\": " + init_json(t.init);
  return out + "}";
}

std::string operation_json(const Operation& op) {
  std::string out = "{\"id\": " + json::quote(op.id) + ", \"type\": " + json::quote(to_string(op.type)) +
                    ", \"inputs\": " + strings(op.inputs) + ", \"outputs\": " + strings(op.outputs);
  if (op.type == OpType::Softmax) {
    out += ", \"attributes\": {\"axis\": " + std::to_string(op.attributes.axis) + "}";
  } else if (op.type == OpType::LayerNorm) {
    out += ", \"attributes\": {\"axis\": " + std::to_string(op.attributes.axis) +
           ", \"epsilon\": " + json::format_number(op.attributes.epsilon) + "}";
  }
  return out + "}";
}

}  // namespace

std::string to_manifest_json(const Workload& w) {
  std::string out = "{\n";
  out += "  \"schema_version\": " +
         json::quote(w.schema_version.empty() ? std::string(kSchemaVersion) : w.schema_version) + ",\n";
  out += "  \"name\": " + json::quote(w.name) + ",\n";
  if (!w.description.empty()) out += "  \"description\": " + json::quote(w.description) + ",\n";
  out += "  \"seed\": " + std::to_string(w.seed) + ",\n";
  out += "  \"tensors\": [\n";
  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    out += "    " + tensor_json(w.tensors[i]) + (i + 1 < w.tensors.size() ? ",\n" : "\n");
  }
  out += "  ],\n  \"operations\": [\n";
  for (std::size_t i = 0; i < w.operations.size(); ++i) {
    out += "    " + operation_json(w.operations[i]) + (i + 1 < w.operations.size() ? ",\n" : "\n");
  }
  out += "  ]";
  if (w.outputs_declared) out += ",\n  \"outputs\": " + strings(w.outputs);
  out += ",\n  \"checks\": {\"atol\": " + json::format_number(w.tolerance.atol) +
         ", \"rtol\": " + json::format_number(w.tolerance.rtol) + "}";
  if (!w.required_backends.empty())
    out += ",\n  \"requirements\": {\"backends\": " + strings(w.required_backends) + "}";
  return out + "\n}\n";
}

std::string workload_fingerprint(const Workload& w) {
  std::string canonical;
  for (const auto& t : w.tensors) canonical += tensor_json(t) + ";";
  for (const auto& op : w.operations) canonical += operation_json(op) + ";";
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(fnv1a64(canonical)));
  return buf;
}

}  // namespace aixray
