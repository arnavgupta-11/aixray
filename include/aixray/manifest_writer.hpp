// Serializes a Workload back to a schema 1.0 manifest.
//
// Used to save generated and minimized test cases. The output parses back to
// an equivalent workload (a unit test checks the round trip).
#pragma once

#include <cstdint>
#include <string>

#include "aixray/workload.hpp"

namespace aixray {

// Pretty-printed manifest JSON, ending in a newline.
std::string to_manifest_json(const Workload& workload);

// 64-bit fingerprint of the workload's structure: tensors (shape, dtype,
// strides, init) and operations. Name and seed are excluded, so two
// benchmarks of the same computation share a fingerprint. 16 hex digits.
std::string workload_fingerprint(const Workload& workload);

}  // namespace aixray
