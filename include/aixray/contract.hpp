// Operation contracts: backend-independent rules that an operation's operands
// must satisfy (shapes, data types, output layout). Reported as AXR-3xx.
//
// Contract checks assume a workload that passed manifest validation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "aixray/diagnostics.hpp"
#include "aixray/workload.hpp"

namespace aixray {

bool is_floating(DType dtype);

// NumPy-style broadcast of two shapes: dimensions are right-aligned, and each
// pair must be equal or contain a 1. Returns nullopt if incompatible.
std::optional<std::vector<std::int64_t>> broadcast_shapes(std::span<const std::int64_t> a,
                                                          std::span<const std::int64_t> b);

// Maps a possibly negative axis into [0, rank). Precondition: in range.
std::size_t normalize_axis(std::int64_t axis, std::size_t rank);

// Checks every operation's operands and appends AXR-3xx diagnostics.
void validate_contracts(const Workload& workload, Diagnostics& diagnostics);

}  // namespace aixray
