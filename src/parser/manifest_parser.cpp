#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "aixray/graph.hpp"
#include "aixray/manifest.hpp"
#include "aixray/text.hpp"

namespace aixray {

namespace {

using json::Type;
using json::Value;

constexpr std::array<std::string_view, 9> kTopLevelKeys{
    "schema_version", "name", "description", "seed", "tensors", "operations", "outputs", "checks", "requirements"};
constexpr std::array<std::string_view, 6> kTensorKeys{"id", "shape", "dtype", "layout", "strides", "init"};
constexpr std::array<std::string_view, 5> kOperationKeys{"id", "type", "inputs", "outputs", "attributes"};
constexpr std::array<std::string_view, 2> kCheckKeys{"atol", "rtol"};
constexpr std::array<std::string_view, 1> kRequirementKeys{"backends"};

constexpr std::size_t kMaxIdentifierLength = 128;

// ---------------------------------------------------------------------------
// Small helpers

// RFC 6901 reference token escaping.
std::string pointer_token(std::string_view key) {
  std::string out;
  for (const char c : key) {
    if (c == '~') {
      out += "~0";
    } else if (c == '/') {
      out += "~1";
    } else {
      out += c;
    }
  }
  return out;
}

std::string child(const std::string& path, std::string_view key) { return path + "/" + pointer_token(key); }
std::string child(const std::string& path, std::size_t index) { return path + "/" + std::to_string(index); }

// [A-Za-z_][A-Za-z0-9_.-]{0,127}
bool valid_identifier(std::string_view s) {
  if (s.empty() || s.size() > kMaxIdentifierLength) return false;
  const auto first = static_cast<unsigned char>(s.front());
  if (!std::isalpha(first) && first != '_') return false;
  return std::all_of(s.begin(), s.end(), [](char c) {
    const auto u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '.' || c == '-';
  });
}

constexpr std::string_view kIdentifierRule =
    "1-128 characters: a letter or '_' followed by letters, digits, '_', '.' or '-'";

std::string lowercase(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::size_t edit_distance(std::string_view a, std::string_view b) {
  std::vector<std::size_t> prev(b.size() + 1);
  std::vector<std::size_t> cur(b.size() + 1);
  for (std::size_t j = 0; j <= b.size(); ++j) prev[j] = j;
  for (std::size_t i = 1; i <= a.size(); ++i) {
    cur[0] = i;
    for (std::size_t j = 1; j <= b.size(); ++j) {
      const std::size_t cost = a[i - 1] == b[j - 1] ? 0 : 1;
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
    }
    std::swap(prev, cur);
  }
  return prev[b.size()];
}

// Closest candidate by case-insensitive edit distance, if it is close enough
// to plausibly be a typo.
template <typename Range>
std::optional<std::string> closest_match(std::string_view word, const Range& candidates) {
  const std::string lw = lowercase(word);
  const std::size_t limit = lw.size() <= 3 ? 1 : 2;
  std::optional<std::string> best;
  std::size_t best_distance = limit + 1;
  for (const auto& candidate : candidates) {
    const std::string_view c = candidate;
    if (c == word) continue;
    const std::size_t d = edit_distance(lw, lowercase(c));
    if (d < best_distance) {
      best_distance = d;
      best = std::string(c);
    }
  }
  return best;
}

std::vector<std::string> to_strings(std::span<const std::string_view> values) { return {values.begin(), values.end()}; }

std::string describe(const Value& v) {
  switch (v.type) {
    case Type::Number: return v.text;
    case Type::String: return json::quote(v.text.size() > 40 ? v.text.substr(0, 40) + "..." : v.text);
    case Type::Bool: return v.boolean ? "true" : "false";
    default: return std::string(json::type_name(v.type));
  }
}

std::string format_shape_strides(const std::vector<std::int64_t>& v) { return format_shape(v); }

// ---------------------------------------------------------------------------
// Reader

class Reader {
 public:
  explicit Reader(Diagnostics& diagnostics) : diag_(diagnostics) {}

  std::optional<Workload> read(const Value& root);

 private:
  Diagnostics& diag_;
  // JSON nodes of successfully parsed tensors and operations, parallel to
  // Workload::tensors / Workload::operations. They point into the document,
  // which outlives the reader.
  std::vector<const Value*> tensor_nodes_;
  std::vector<const Value*> op_nodes_;

  void check_members(const Value& object, const std::string& path, std::span<const std::string_view> allowed);
  const Value* field(const Value& object, std::string_view key, Type type, const std::string& path, bool required);
  void type_mismatch(const Value& v, std::string_view expected, const std::string& path);
  std::optional<std::int64_t> integer(const Value& v, const std::string& path);
  std::optional<std::vector<std::string>> string_list(const Value& v, const std::string& path);

  std::optional<TensorDescriptor> read_tensor(const Value& v, const std::string& path);
  std::optional<InitSpec> read_init(const Value& v, const std::string& path);
  std::optional<Operation> read_operation(const Value& v, const std::string& path);
  void read_attributes(const Value& v, const std::string& path, Operation& op, bool& ok);
  void read_checks(const Value& v, Tolerance& tolerance);
  void read_requirements(const Value& v, Workload& w);

  bool check_graph(Workload& w, const Value& root);
};

void Reader::check_members(const Value& object, const std::string& path, std::span<const std::string_view> allowed) {
  for (std::size_t i = 0; i < object.keys.size(); ++i) {
    const std::string& key = object.keys[i];
    for (std::size_t j = 0; j < i; ++j) {
      if (object.keys[j] == key) {
        auto& d =
            diag_.report(codes::kDuplicateKey, "Key " + single_quoted(key) + " appears more than once in this object",
                         child(path, key), object.key_pos[i]);
        d.hint = "remove one of the duplicate entries; JSON readers disagree on which one wins";
        break;
      }
    }
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      auto& d = diag_.report(codes::kUnknownField, "Unknown field " + single_quoted(key) + " is ignored",
                             child(path, key), object.key_pos[i]);
      if (auto suggestion = closest_match(key, allowed)) d.hint = "did you mean " + single_quoted(*suggestion) + "?";
    }
  }
}

void Reader::type_mismatch(const Value& v, std::string_view expected, const std::string& path) {
  auto& d =
      diag_.report(codes::kWrongType,
                   "Expected " + std::string(expected) + ", got " + std::string(json::type_name(v.type)), path, v.pos);
  d.expected = {std::string(expected)};
  d.received = {describe(v)};
}

const Value* Reader::field(const Value& object, std::string_view key, Type type, const std::string& path,
                           bool required) {
  const Value* v = object.find(key);
  if (v == nullptr) {
    if (required) {
      diag_.report(codes::kMissingField, "Missing required field " + single_quoted(key),
                   path.empty() ? std::string() : path, object.pos);
    }
    return nullptr;
  }
  if (v->type != type) {
    type_mismatch(*v, std::string("a JSON ") + std::string(json::type_name(type)), child(path, key));
    return nullptr;
  }
  return v;
}

std::optional<std::int64_t> Reader::integer(const Value& v, const std::string& path) {
  if (v.type != Type::Number) {
    type_mismatch(v, "an integer", path);
    return std::nullopt;
  }
  if (!v.number_is_integer) {
    auto& d = diag_.report(codes::kWrongType, "Expected an integer, got " + v.text, path, v.pos);
    d.expected = {"an integer"};
    d.received = {v.text};
    return std::nullopt;
  }
  auto value = v.as_int64();
  if (!value) {
    diag_.report(codes::kInvalidValue, "Integer " + v.text + " is outside the signed 64-bit range", path, v.pos);
  }
  return value;
}

std::optional<std::vector<std::string>> Reader::string_list(const Value& v, const std::string& path) {
  std::vector<std::string> out;
  bool ok = true;
  for (std::size_t k = 0; k < v.items.size(); ++k) {
    const Value& item = v.items[k];
    if (item.type != Type::String) {
      type_mismatch(item, "a tensor id string", child(path, k));
      ok = false;
      continue;
    }
    out.push_back(item.text);
  }
  if (!ok) return std::nullopt;
  return out;
}

// ---------------------------------------------------------------------------
// Tensors

std::optional<TensorDescriptor> Reader::read_tensor(const Value& v, const std::string& path) {
  if (v.type != Type::Object) {
    type_mismatch(v, "a tensor object", path);
    return std::nullopt;
  }
  check_members(v, path, kTensorKeys);

  TensorDescriptor t;
  t.source = v.pos;
  bool ok = true;

  if (const Value* id = field(v, "id", Type::String, path, true)) {
    if (!valid_identifier(id->text)) {
      auto& d =
          diag_.report(codes::kInvalidTensorId, "Tensor id " + json::quote(id->text) + " is not a valid identifier",
                       child(path, "id"), id->pos);
      d.expected = {std::string(kIdentifierRule)};
      ok = false;
    } else {
      t.id = id->text;
    }
  } else {
    ok = false;
  }
  const std::string label = t.id.empty() ? "this tensor" : "tensor " + single_quoted(t.id);

  if (const Value* shape = field(v, "shape", Type::Array, path, true)) {
    const std::string shape_path = child(path, "shape");
    if (shape->items.empty() || shape->items.size() > kMaxRank) {
      auto& d = diag_.report(codes::kInvalidRank,
                             "Rank of " + label + " must be between 1 and " + std::to_string(kMaxRank) + ", got " +
                                 std::to_string(shape->items.size()),
                             shape_path, shape->pos);
      d.expected = {"1 to " + std::to_string(kMaxRank) + " dimensions"};
      d.received = {std::to_string(shape->items.size()) + " dimensions"};
      if (shape->items.empty()) d.hint = "scalars are not supported in schema 1.0; use shape [1]";
      ok = false;
    } else {
      for (std::size_t k = 0; k < shape->items.size(); ++k) {
        const auto dim = integer(shape->items[k], child(shape_path, k));
        if (!dim) {
          ok = false;
        } else if (*dim < 1) {
          auto& d = diag_.report(
              codes::kInvalidDimension,
              "Dimension " + std::to_string(k) + " of " + label + " must be at least 1, got " + std::to_string(*dim),
              child(shape_path, k), shape->items[k].pos);
          d.expected = {"integer >= 1"};
          d.received = {std::to_string(*dim)};
          if (*dim == 0) d.hint = "zero-sized tensors are not supported in schema 1.0";
          ok = false;
        } else {
          t.shape.push_back(*dim);
        }
      }
    }
  } else {
    ok = false;
  }

  if (const Value* dtype = field(v, "dtype", Type::String, path, true)) {
    if (auto parsed = parse_dtype(dtype->text)) {
      t.dtype = *parsed;
    } else {
      auto& d = diag_.report(codes::kUnknownDType, "Unknown dtype " + json::quote(dtype->text) + " for " + label,
                             child(path, "dtype"), dtype->pos);
      d.expected = to_strings(dtype_names());
      d.received = {dtype->text};
      if (auto alias = dtype_from_alias(dtype->text)) {
        d.hint = "use the canonical name " + single_quoted(to_string(*alias));
      }
      ok = false;
    }
  } else {
    ok = false;
  }

  if (const Value* layout = field(v, "layout", Type::String, path, false)) {
    if (auto parsed = parse_layout(layout->text)) {
      t.layout = *parsed;
    } else {
      auto& d = diag_.report(codes::kUnknownLayout, "Unknown layout " + json::quote(layout->text) + " for " + label,
                             child(path, "layout"), layout->pos);
      d.expected = to_strings(layout_names());
      d.received = {layout->text};
      if (auto suggestion = closest_match(layout->text, layout_names())) {
        d.hint = "did you mean " + single_quoted(*suggestion) + "?";
      }
      ok = false;
    }
  } else if (v.find("layout") != nullptr) {
    ok = false;  // present with the wrong type; already reported
  }

  const Value* strides = field(v, "strides", Type::Array, path, false);
  if (strides == nullptr && v.find("strides") != nullptr) ok = false;

  if (const Value* init = field(v, "init", Type::Object, path, false)) {
    if (auto spec = read_init(*init, child(path, "init"))) {
      t.init = *spec;
      t.init_declared = true;
    } else {
      ok = false;
    }
  } else if (v.find("init") != nullptr) {
    ok = false;
  }

  if (!ok) return std::nullopt;

  // Size checks need a complete, valid shape.
  const auto count = checked_element_count(t.shape);
  const auto max_elements = std::numeric_limits<std::int64_t>::max() / static_cast<std::int64_t>(element_size(t.dtype));
  if (!count || *count > max_elements) {
    diag_.report(codes::kTensorTooLarge,
                 "Size in bytes of " + label + " " + format_shape(t.shape) + " does not fit in 64 bits",
                 child(path, "shape"), v.find("shape")->pos);
    return std::nullopt;
  }

  if (strides == nullptr) {
    if (t.layout == Layout::Strided) {
      auto& d = diag_.report(codes::kLayoutStrideMismatch,
                             "Layout 'strided' requires an explicit 'strides' array for " + label, path, v.pos);
      d.hint = "add \"strides\" (in elements), or use \"layout\": \"contiguous\"";
      return std::nullopt;
    }
    t.strides = row_major_strides(t.shape);
    return t;
  }

  const std::string strides_path = child(path, "strides");
  if (strides->items.size() != t.shape.size()) {
    auto& d = diag_.report(codes::kStridesRankMismatch,
                           "Tensor " + single_quoted(t.id) + " has rank " + std::to_string(t.shape.size()) + " but " +
                               std::to_string(strides->items.size()) + " strides",
                           strides_path, strides->pos);
    d.expected = {std::to_string(t.shape.size()) + " strides"};
    d.received = {std::to_string(strides->items.size()) + " strides"};
    return std::nullopt;
  }
  for (std::size_t k = 0; k < strides->items.size(); ++k) {
    const auto stride = integer(strides->items[k], child(strides_path, k));
    if (!stride) {
      ok = false;
    } else if (*stride < 1) {
      auto& d = diag_.report(
          codes::kInvalidStride,
          "Stride " + std::to_string(k) + " of " + label + " must be at least 1, got " + std::to_string(*stride),
          child(strides_path, k), strides->items[k].pos);
      d.expected = {"integer >= 1 (in elements)"};
      d.received = {std::to_string(*stride)};
      if (*stride == 0) d.hint = "broadcast (zero) strides are not supported in schema 1.0";
      ok = false;
    } else {
      t.strides.push_back(*stride);
    }
  }
  if (!ok) return std::nullopt;

  if (!checked_storage_extent(t.shape, t.strides)) {
    diag_.report(codes::kTensorTooLarge,
                 "Storage reachable through the strides of " + label + " does not fit in 64 bits", strides_path,
                 strides->pos);
    return std::nullopt;
  }

  if (t.layout == Layout::Contiguous && !is_row_major(t.shape, t.strides)) {
    auto& d =
        diag_.report(codes::kLayoutStrideMismatch,
                     "Tensor " + single_quoted(t.id) + " is declared contiguous but its strides are not row-major",
                     strides_path, strides->pos);
    d.expected = {"strides " + format_shape_strides(row_major_strides(t.shape)) + " (row-major)"};
    d.received = {"strides " + format_shape_strides(t.strides)};
    d.hint = "use \"layout\": \"strided\" for non-contiguous views, or remove \"strides\"";
    return std::nullopt;
  }

  if (!provably_non_overlapping(t.shape, t.strides)) {
    auto& d = diag_.report(codes::kStridesMayOverlap,
                           "Strides " + format_shape_strides(t.strides) + " of " + label +
                               " may map different indices to the same element",
                           strides_path, strides->pos);
    d.hint = "writing to an overlapping tensor is undefined; this is only safe for read-only inputs";
  }
  return t;
}

std::optional<InitSpec> Reader::read_init(const Value& v, const std::string& path) {
  const Value* kind = field(v, "distribution", Type::String, path, true);
  if (kind == nullptr) return std::nullopt;

  static constexpr std::array<std::string_view, 3> kKinds{"uniform", "normal", "constant"};
  static constexpr std::array<std::string_view, 3> kUniformKeys{"distribution", "low", "high"};
  static constexpr std::array<std::string_view, 3> kNormalKeys{"distribution", "mean", "std"};
  static constexpr std::array<std::string_view, 2> kConstantKeys{"distribution", "value"};

  InitSpec spec;
  std::span<const std::string_view> keys;
  if (kind->text == "uniform") {
    spec.kind = InitKind::Uniform;
    keys = kUniformKeys;
  } else if (kind->text == "normal") {
    spec.kind = InitKind::Normal;
    keys = kNormalKeys;
  } else if (kind->text == "constant") {
    spec.kind = InitKind::Constant;
    keys = kConstantKeys;
  } else {
    auto& d = diag_.report(codes::kInvalidInit, "Unknown distribution " + json::quote(kind->text),
                           child(path, "distribution"), kind->pos);
    d.expected = to_strings(kKinds);
    d.received = {kind->text};
    return std::nullopt;
  }

  bool ok = true;
  for (std::size_t i = 0; i < v.keys.size(); ++i) {
    const std::string& key = v.keys[i];
    bool duplicate = false;
    for (std::size_t j = 0; j < i; ++j) duplicate = duplicate || v.keys[j] == key;
    if (duplicate) {
      diag_.report(codes::kDuplicateKey, "Key " + single_quoted(key) + " appears more than once", child(path, key),
                   v.key_pos[i]);
      ok = false;
      continue;
    }
    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
      auto& d = diag_.report(codes::kInvalidInit,
                             "Distribution " + single_quoted(kind->text) + " has no parameter " + single_quoted(key),
                             child(path, key), v.key_pos[i]);
      d.expected = to_strings(keys);
      d.received = {key};
      ok = false;
      continue;
    }
    if (key == "distribution") continue;
    const Value& value = v.items[i];
    if (value.type != Type::Number) {
      type_mismatch(value, "a number", child(path, key));
      ok = false;
      continue;
    }
    if (key == "low") spec.low = value.number;
    if (key == "high") spec.high = value.number;
    if (key == "mean") spec.mean = value.number;
    if (key == "std") spec.stddev = value.number;
    if (key == "value") spec.value = value.number;
  }
  if (!ok) return std::nullopt;

  if (spec.kind == InitKind::Uniform && !(spec.low < spec.high)) {
    auto& d = diag_.report(codes::kInvalidInit,
                           "Uniform distribution needs low < high, got low=" + json::format_number(spec.low) +
                               ", high=" + json::format_number(spec.high),
                           path, v.pos);
    d.expected = {"low < high"};
    return std::nullopt;
  }
  if (spec.kind == InitKind::Normal && !(spec.stddev > 0.0)) {
    auto& d =
        diag_.report(codes::kInvalidInit, "Normal distribution needs std > 0, got " + json::format_number(spec.stddev),
                     child(path, "std"), v.pos);
    d.expected = {"std > 0"};
    return std::nullopt;
  }
  return spec;
}

// ---------------------------------------------------------------------------
// Operations

void Reader::read_attributes(const Value& v, const std::string& path, Operation& op, bool& ok) {
  const auto allowed = allowed_attributes(op.type);
  for (std::size_t i = 0; i < v.keys.size(); ++i) {
    const std::string& key = v.keys[i];
    const Value& value = v.items[i];
    const std::string attr_path = child(path, key);

    bool duplicate = false;
    for (std::size_t j = 0; j < i; ++j) duplicate = duplicate || v.keys[j] == key;
    if (duplicate) {
      diag_.report(codes::kDuplicateKey, "Attribute " + single_quoted(key) + " appears more than once", attr_path,
                   v.key_pos[i]);
      ok = false;
      continue;
    }

    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      auto& d = diag_.report(
          codes::kInvalidAttribute,
          "Operation type " + single_quoted(to_string(op.type)) + " has no attribute " + single_quoted(key), attr_path,
          v.key_pos[i]);
      d.expected = allowed.empty() ? std::vector<std::string>{"no attributes"} : to_strings(allowed);
      d.received = {key};
      if (auto suggestion = closest_match(key, allowed)) d.hint = "did you mean " + single_quoted(*suggestion) + "?";
      ok = false;
      continue;
    }

    if (key == "axis") {
      if (auto axis = integer(value, attr_path)) {
        op.attributes.axis = *axis;
      } else {
        ok = false;
      }
    } else if (key == "epsilon") {
      if (value.type != Type::Number) {
        type_mismatch(value, "a positive number", attr_path);
        ok = false;
      } else if (!(value.number > 0.0) || !std::isfinite(value.number)) {
        auto& d =
            diag_.report(codes::kInvalidAttribute, "Attribute 'epsilon' must be a positive number, got " + value.text,
                         attr_path, value.pos);
        d.expected = {"number > 0"};
        d.received = {value.text};
        ok = false;
      } else {
        op.attributes.epsilon = value.number;
      }
    }
  }
}

std::optional<Operation> Reader::read_operation(const Value& v, const std::string& path) {
  if (v.type != Type::Object) {
    type_mismatch(v, "an operation object", path);
    return std::nullopt;
  }
  check_members(v, path, kOperationKeys);

  Operation op;
  op.source = v.pos;
  bool ok = true;
  bool type_known = false;

  if (const Value* id = field(v, "id", Type::String, path, true)) {
    if (!valid_identifier(id->text)) {
      auto& d =
          diag_.report(codes::kInvalidOpId, "Operation id " + json::quote(id->text) + " is not a valid identifier",
                       child(path, "id"), id->pos);
      d.expected = {std::string(kIdentifierRule)};
      ok = false;
    } else {
      op.id = id->text;
    }
  } else {
    ok = false;
  }

  if (const Value* type = field(v, "type", Type::String, path, true)) {
    if (auto parsed = parse_op_type(type->text)) {
      op.type = *parsed;
      type_known = true;
    } else {
      auto& d = diag_.report(codes::kUnsupportedOp, "Operation type " + json::quote(type->text) + " is not supported",
                             child(path, "type"), type->pos);
      d.expected = to_strings(op_type_names());
      d.received = {type->text};
      if (auto suggestion = closest_match(type->text, op_type_names())) {
        d.hint = "did you mean " + single_quoted(*suggestion) + "? (operation names are lowercase)";
      }
      ok = false;
    }
  } else {
    ok = false;
  }

  const Value* inputs = field(v, "inputs", Type::Array, path, true);
  const Value* outputs = field(v, "outputs", Type::Array, path, true);
  if (inputs != nullptr) {
    if (auto list = string_list(*inputs, child(path, "inputs")))
      op.inputs = std::move(*list);
    else
      ok = false;
  } else {
    ok = false;
  }
  if (outputs != nullptr) {
    if (auto list = string_list(*outputs, child(path, "outputs")))
      op.outputs = std::move(*list);
    else
      ok = false;
  } else {
    ok = false;
  }

  if (type_known && inputs != nullptr && outputs != nullptr) {
    const Arity a = arity(op.type);
    const std::string name = single_quoted(to_string(op.type));
    if (inputs->items.size() < a.min_inputs || inputs->items.size() > a.max_inputs) {
      std::string expected = std::to_string(a.min_inputs);
      if (op.type == OpType::LayerNorm) {
        expected = "1 (x) or 3 (x, gamma, beta)";
      } else if (a.max_inputs != a.min_inputs) {
        expected += " to " + std::to_string(a.max_inputs);
      }
      auto& d = diag_.report(
          codes::kWrongInputCount,
          "Operation " + name + " takes " + expected + " input(s), got " + std::to_string(inputs->items.size()),
          child(path, "inputs"), inputs->pos);
      d.expected = {expected + " input(s)"};
      d.received = {std::to_string(inputs->items.size()) + " input(s)"};
      ok = false;
    } else if (op.type == OpType::LayerNorm && inputs->items.size() == 2) {
      auto& d = diag_.report(codes::kWrongInputCount, "Operation 'layernorm' takes 1 or 3 inputs, got 2",
                             child(path, "inputs"), inputs->pos);
      d.expected = {"1 (x) or 3 (x, gamma, beta) input(s)"};
      d.received = {"2 input(s)"};
      ok = false;
    }
    if (outputs->items.size() != a.outputs) {
      auto& d = diag_.report(codes::kWrongOutputCount,
                             "Operation " + name + " produces " + std::to_string(a.outputs) + " output(s), got " +
                                 std::to_string(outputs->items.size()),
                             child(path, "outputs"), outputs->pos);
      d.expected = {std::to_string(a.outputs) + " output(s)"};
      d.received = {std::to_string(outputs->items.size()) + " output(s)"};
      ok = false;
    }
  }

  if (const Value* attributes = field(v, "attributes", Type::Object, path, false)) {
    if (type_known) read_attributes(*attributes, child(path, "attributes"), op, ok);
  } else if (v.find("attributes") != nullptr) {
    ok = false;
  }

  if (!ok) return std::nullopt;
  return op;
}

// ---------------------------------------------------------------------------
// Optional sections

void Reader::read_checks(const Value& v, Tolerance& tolerance) {
  const std::string path = "/checks";
  check_members(v, path, kCheckKeys);
  for (const std::string_view key : kCheckKeys) {
    const Value* value = field(v, key, Type::Number, path, false);
    if (value == nullptr) continue;
    if (!(value->number >= 0.0) || !std::isfinite(value->number)) {
      auto& d = diag_.report(codes::kInvalidValue,
                             "Tolerance " + single_quoted(key) + " must be a non-negative number, got " + value->text,
                             child(path, key), value->pos);
      d.expected = {"number >= 0"};
      d.received = {value->text};
      continue;
    }
    (key == "atol" ? tolerance.atol : tolerance.rtol) = value->number;
  }
}

void Reader::read_requirements(const Value& v, Workload& w) {
  const std::string path = "/requirements";
  check_members(v, path, kRequirementKeys);
  const Value* backends = field(v, "backends", Type::Array, path, false);
  if (backends == nullptr) return;
  const std::string backends_path = child(path, "backends");
  std::unordered_set<std::string> seen;
  for (std::size_t k = 0; k < backends->items.size(); ++k) {
    const Value& item = backends->items[k];
    if (item.type != Type::String) {
      type_mismatch(item, "a backend name string", child(backends_path, k));
      continue;
    }
    if (!valid_identifier(item.text)) {
      auto& d =
          diag_.report(codes::kInvalidValue, "Backend name " + json::quote(item.text) + " is not a valid identifier",
                       child(backends_path, k), item.pos);
      d.expected = {std::string(kIdentifierRule)};
      continue;
    }
    if (!seen.insert(item.text).second) {
      diag_.report(codes::kInvalidValue, "Backend " + single_quoted(item.text) + " is listed more than once",
                   child(backends_path, k), item.pos);
      continue;
    }
    w.required_backends.push_back(item.text);
  }
}

// ---------------------------------------------------------------------------
// Graph phase

bool Reader::check_graph(Workload& w, const Value& root) {
  bool ok = true;

  std::vector<std::string> tensor_ids;
  std::unordered_map<std::string, std::size_t> tensor_index;
  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    tensor_ids.push_back(w.tensors[i].id);
    tensor_index.emplace(w.tensors[i].id, i);
  }

  std::unordered_map<std::string, std::size_t> producer;
  std::unordered_set<std::string> referenced;

  for (std::size_t i = 0; i < w.operations.size(); ++i) {
    const Operation& op = w.operations[i];
    const Value& node = *op_nodes_[i];
    const std::string path = child("/operations", i);

    auto check_refs = [&](const std::vector<std::string>& refs, std::string_view list_name) {
      const Value& list = *node.find(list_name);
      for (std::size_t k = 0; k < refs.size(); ++k) {
        referenced.insert(refs[k]);
        if (tensor_index.contains(refs[k])) continue;
        auto& d =
            diag_.report(codes::kUnknownTensor,
                         "Operation " + single_quoted(op.id) + " refers to undeclared tensor " + single_quoted(refs[k]),
                         child(child(path, list_name), k), list.items[k].pos);
        if (auto suggestion = closest_match(refs[k], tensor_ids)) {
          d.hint = "did you mean " + single_quoted(*suggestion) + "?";
        } else {
          d.hint = "declare the tensor in \"tensors\"";
        }
        ok = false;
      }
    };
    check_refs(op.inputs, "inputs");
    check_refs(op.outputs, "outputs");

    const Value& outputs = *node.find("outputs");
    for (std::size_t k = 0; k < op.outputs.size(); ++k) {
      const std::string& out = op.outputs[k];
      if (std::find(op.inputs.begin(), op.inputs.end(), out) != op.inputs.end()) {
        auto& d = diag_.report(codes::kInPlaceOperation,
                               "Operation " + single_quoted(op.id) + " reads and writes tensor " + single_quoted(out),
                               child(child(path, "outputs"), k), outputs.items[k].pos);
        d.hint = "in-place updates are not supported in schema 1.0; write to a new tensor";
        ok = false;
      }
      if (auto [it, inserted] = producer.emplace(out, i); !inserted) {
        auto& d = diag_.report(codes::kMultipleProducers,
                               "Tensor " + single_quoted(out) + " is written by operation " + single_quoted(op.id) +
                                   " but was already written by " + single_quoted(w.operations[it->second].id),
                               child(child(path, "outputs"), k), outputs.items[k].pos);
        d.hint = "each tensor must have at most one producer (single assignment)";
        ok = false;
      }
    }
  }
  if (!ok) return false;

  // Axis attributes must address a dimension of the first input.
  for (std::size_t i = 0; i < w.operations.size(); ++i) {
    const Operation& op = w.operations[i];
    if (op.type != OpType::Softmax && op.type != OpType::LayerNorm) continue;
    const auto rank = static_cast<std::int64_t>(w.tensors[tensor_index.at(op.inputs.front())].rank());
    const std::int64_t axis = op.attributes.axis;
    if (axis >= -rank && axis < rank) continue;
    const Value* attrs = op_nodes_[i]->find("attributes");
    const Value* axis_node = attrs != nullptr ? attrs->find("axis") : nullptr;
    auto& d = diag_.report(codes::kInvalidAttribute,
                           "Axis " + std::to_string(axis) + " of operation " + single_quoted(op.id) +
                               " is out of range for input " + single_quoted(op.inputs.front()) + " of rank " +
                               std::to_string(rank),
                           child(child(child("/operations", i), "attributes"), "axis"),
                           axis_node != nullptr ? axis_node->pos : op_nodes_[i]->pos);
    d.expected = {"axis in [" + std::to_string(-rank) + ", " + std::to_string(rank - 1) + "]"};
    d.received = {std::to_string(axis)};
    ok = false;
  }
  if (!ok) return false;

  const GraphInfo graph = analyze_graph(w.tensors, w.operations);
  if (!graph.unordered_operations.empty()) {
    std::string ids;
    for (const std::size_t i : graph.unordered_operations) {
      if (!ids.empty()) ids += ", ";
      ids += w.operations[i].id;
    }
    const std::size_t first = graph.unordered_operations.front();
    auto& d = diag_.report(codes::kCycle, "Operations cannot be ordered because they form or depend on a cycle: " + ids,
                           child("/operations", first), op_nodes_[first]->pos);
    d.hint = "follow the inputs and outputs of these operations to find the loop";
    return false;
  }
  w.execution_order = graph.topological_order;
  w.inputs = graph.graph_inputs;

  if (w.outputs_declared) {
    const Value& list = *root.find("outputs");
    for (std::size_t k = 0; k < w.outputs.size(); ++k) {
      const std::string& out = w.outputs[k];
      const std::string path = child("/outputs", k);
      if (!tensor_index.contains(out)) {
        auto& d =
            diag_.report(codes::kUnknownTensor, "Declared output " + single_quoted(out) + " is not a declared tensor",
                         path, list.items[k].pos);
        if (auto suggestion = closest_match(out, tensor_ids))
          d.hint = "did you mean " + single_quoted(*suggestion) + "?";
        ok = false;
      } else if (!producer.contains(out)) {
        auto& d = diag_.report(codes::kOutputNotProduced,
                               "Declared output " + single_quoted(out) + " is not written by any operation", path,
                               list.items[k].pos);
        d.hint = "outputs must be produced by the graph; inputs cannot be outputs";
        ok = false;
      }
    }
  } else {
    w.outputs = graph.graph_outputs;
  }

  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    const TensorDescriptor& t = w.tensors[i];
    if (!t.init_declared || !producer.contains(t.id)) continue;
    auto& d = diag_.report(codes::kInitIgnored,
                           "Tensor " + single_quoted(t.id) + " is computed by operation " +
                               single_quoted(w.operations[producer.at(t.id)].id) + ", so its \"init\" is ignored",
                           child(child("/tensors", i), "init"), tensor_nodes_[i]->find("init")->pos);
    d.hint = "only graph inputs are initialized; remove \"init\" from this tensor";
  }

  for (std::size_t i = 0; i < w.tensors.size(); ++i) {
    if (referenced.contains(w.tensors[i].id)) continue;
    auto& d = diag_.report(codes::kUnusedTensor,
                           "Tensor " + single_quoted(w.tensors[i].id) + " is declared but no operation uses it",
                           child("/tensors", i), tensor_nodes_[i]->pos);
    d.hint = "remove it, or connect it to an operation";
  }
  return ok;
}

// ---------------------------------------------------------------------------

std::optional<Workload> Reader::read(const Value& root) {
  if (root.type != Type::Object) {
    auto& d = diag_.report(codes::kRootNotObject,
                           "The manifest must be a JSON object, got " + std::string(json::type_name(root.type)), "",
                           root.pos);
    d.hint = "see docs/workload-schema.md for the expected structure";
    return std::nullopt;
  }
  check_members(root, "", kTopLevelKeys);

  Workload w;

  // The schema version decides how everything else is read, so stop early
  // if it is missing or unsupported.
  const Value* version = field(root, "schema_version", Type::String, "", true);
  if (version == nullptr) return std::nullopt;
  if (version->text != kSchemaVersion) {
    auto& d =
        diag_.report(codes::kUnsupportedSchema, "Schema version " + json::quote(version->text) + " is not supported",
                     "/schema_version", version->pos);
    d.expected = {std::string(kSchemaVersion)};
    d.received = {version->text};
    return std::nullopt;
  }
  w.schema_version = version->text;

  if (const Value* name = field(root, "name", Type::String, "", true)) {
    if (!valid_identifier(name->text)) {
      auto& d =
          diag_.report(codes::kInvalidValue, "Workload name " + json::quote(name->text) + " is not a valid identifier",
                       "/name", name->pos);
      d.expected = {std::string(kIdentifierRule)};
    } else {
      w.name = name->text;
    }
  }

  if (const Value* description = field(root, "description", Type::String, "", false)) {
    w.description = description->text;
  }

  if (const Value* seed = field(root, "seed", Type::Number, "", true)) {
    if (auto value = seed->as_uint64()) {
      w.seed = *value;
    } else {
      auto& d = diag_.report(codes::kInvalidValue, "Seed must be an integer between 0 and 2^64-1, got " + seed->text,
                             "/seed", seed->pos);
      d.expected = {"integer in [0, 18446744073709551615]"};
      d.received = {seed->text};
    }
  }

  if (const Value* tensors = field(root, "tensors", Type::Array, "", true)) {
    if (tensors->items.empty()) {
      diag_.report(codes::kEmptyList, "A workload must declare at least one tensor", "/tensors", tensors->pos);
    }
    std::unordered_map<std::string, std::size_t> seen;
    for (std::size_t i = 0; i < tensors->items.size(); ++i) {
      const std::string path = child("/tensors", i);
      auto tensor = read_tensor(tensors->items[i], path);
      if (!tensor) continue;
      if (auto [it, inserted] = seen.emplace(tensor->id, i); !inserted) {
        diag_.report(
            codes::kDuplicateTensorId,
            "Tensor id " + single_quoted(tensor->id) + " is already declared at /tensors/" + std::to_string(it->second),
            child(path, "id"), tensors->items[i].find("id")->pos);
        continue;
      }
      tensor_nodes_.push_back(&tensors->items[i]);
      w.tensors.push_back(std::move(*tensor));
    }
  }

  if (const Value* operations = field(root, "operations", Type::Array, "", true)) {
    if (operations->items.empty()) {
      diag_.report(codes::kEmptyList, "A workload must contain at least one operation", "/operations", operations->pos);
    }
    std::unordered_map<std::string, std::size_t> seen;
    for (std::size_t i = 0; i < operations->items.size(); ++i) {
      const std::string path = child("/operations", i);
      auto op = read_operation(operations->items[i], path);
      if (!op) continue;
      if (auto [it, inserted] = seen.emplace(op->id, i); !inserted) {
        diag_.report(
            codes::kDuplicateOpId,
            "Operation id " + single_quoted(op->id) + " is already used at /operations/" + std::to_string(it->second),
            child(path, "id"), operations->items[i].find("id")->pos);
        continue;
      }
      op_nodes_.push_back(&operations->items[i]);
      w.operations.push_back(std::move(*op));
    }
  }

  if (const Value* outputs = field(root, "outputs", Type::Array, "", false)) {
    if (auto list = string_list(*outputs, "/outputs")) {
      std::unordered_set<std::string> seen;
      for (std::size_t k = 0; k < list->size(); ++k) {
        if (!seen.insert((*list)[k]).second) {
          diag_.report(codes::kInvalidValue, "Output " + single_quoted((*list)[k]) + " is listed more than once",
                       child("/outputs", k), outputs->items[k].pos);
        }
      }
      if (list->empty()) {
        diag_.report(codes::kEmptyList, "\"outputs\" must name at least one tensor when present", "/outputs",
                     outputs->pos);
      }
      w.outputs = std::move(*list);
      w.outputs_declared = true;
    }
  }

  if (const Value* checks = field(root, "checks", Type::Object, "", false)) read_checks(*checks, w.tolerance);
  if (const Value* requirements = field(root, "requirements", Type::Object, "", false))
    read_requirements(*requirements, w);

  if (diag_.has_errors()) return std::nullopt;
  if (!check_graph(w, root)) return std::nullopt;
  return w;
}

}  // namespace

ManifestResult parse_manifest(std::string_view json_text) {
  Diagnostics diagnostics;
  ManifestResult result;
  json::ParseResult parsed = json::parse(json_text);
  if (parsed.value) {
    Reader reader(diagnostics);
    result.workload = reader.read(*parsed.value);
  } else {
    const json::ParseError error = parsed.error.value_or(json::ParseError{"malformed JSON", {}});
    auto& d = diagnostics.report(codes::kMalformedJson, error.message, "", error.pos);
    d.hint = "the manifest must be strict JSON (no comments, no trailing commas)";
  }
  if (diagnostics.has_errors()) result.workload.reset();
  result.diagnostics = diagnostics.items();
  return result;
}

ManifestResult load_manifest(const std::filesystem::path& path) {
  auto unreadable = [&](std::string message) {
    Diagnostics diagnostics;
    diagnostics.report(codes::kFileUnreadable, std::move(message));
    ManifestResult result;
    result.diagnostics = diagnostics.items();
    return result;
  };

  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    return unreadable("'" + path.string() + "' does not exist or is not a regular file");
  }
  const auto size = std::filesystem::file_size(path, ec);
  if (ec) return unreadable("cannot determine the size of '" + path.string() + "': " + ec.message());
  if (size > kMaxManifestBytes) {
    return unreadable("'" + path.string() + "' is " + std::to_string(size) + " bytes; the limit is " +
                      std::to_string(kMaxManifestBytes) + " bytes");
  }

  std::ifstream in(path, std::ios::binary);
  std::string text(static_cast<std::size_t>(size), '\0');
  if (!in || !in.read(text.data(), static_cast<std::streamsize>(size))) {
    return unreadable("cannot read '" + path.string() + "'");
  }
  return parse_manifest(text);
}

}  // namespace aixray
