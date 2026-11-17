// Deterministic, platform-independent random input generation.
//
// The standard library's distributions are implementation-defined, so the
// same seed could give different values with libstdc++ and libc++. AIXRay
// uses its own generator (xoshiro256** seeded through SplitMix64) and its
// own conversions, so integer streams and uniform values are bit-identical
// everywhere. Normal values use std::log/std::sqrt/std::cos and may differ
// in the last bit across C libraries.
#pragma once

#include <cstdint>
#include <string_view>

#include "aixray/host_tensor.hpp"

namespace aixray {

std::uint64_t splitmix64(std::uint64_t& state);

class Xoshiro256 {
 public:
  explicit Xoshiro256(std::uint64_t seed);
  std::uint64_t next();
  // Uniform double in [0, 1) with 53 random bits.
  double uniform01();

 private:
  std::uint64_t s_[4];
};

// 64-bit FNV-1a hash.
std::uint64_t fnv1a64(std::string_view bytes, std::uint64_t hash = 0xcbf29ce484222325ull);

// Seed of the stream for one tensor: depends on the workload seed and the
// tensor id only, so adding or reordering tensors does not change the values
// of the others.
std::uint64_t tensor_stream_seed(std::uint64_t workload_seed, std::string_view tensor_id);

// Fills `tensor` according to its descriptor's InitSpec, in row-major order.
void fill_input(HostTensor& tensor, std::uint64_t workload_seed);

}  // namespace aixray
