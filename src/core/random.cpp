#include "aixray/random.hpp"

#include <cmath>
#include <numbers>

namespace aixray {

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

namespace {

std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

}  // namespace

Xoshiro256::Xoshiro256(std::uint64_t seed) {
  std::uint64_t state = seed;
  for (auto& word : s_) word = splitmix64(state);
}

std::uint64_t Xoshiro256::next() {
  const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
  const std::uint64_t t = s_[1] << 17;
  s_[2] ^= s_[0];
  s_[3] ^= s_[1];
  s_[1] ^= s_[2];
  s_[0] ^= s_[3];
  s_[2] ^= t;
  s_[3] = rotl(s_[3], 45);
  return result;
}

double Xoshiro256::uniform01() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

std::uint64_t fnv1a64(std::string_view bytes, std::uint64_t hash) {
  for (const char c : bytes) {
    hash ^= static_cast<std::uint8_t>(c);
    hash *= 0x100000001b3ull;
  }
  return hash;
}

std::uint64_t tensor_stream_seed(std::uint64_t workload_seed, std::string_view tensor_id) {
  std::uint64_t state = workload_seed ^ fnv1a64(tensor_id);
  return splitmix64(state);
}

void fill_input(HostTensor& tensor, std::uint64_t workload_seed) {
  const TensorDescriptor& desc = tensor.descriptor();
  const InitSpec& spec = desc.init;
  Xoshiro256 rng(tensor_stream_seed(workload_seed, desc.id));

  for_each_index(desc.shape, [&](std::span<const std::int64_t> index) {
    double value = 0.0;
    switch (spec.kind) {
      case InitKind::Uniform:
        value = spec.low + (spec.high - spec.low) * rng.uniform01();
        break;
      case InitKind::Normal: {
        // Box-Muller; u1 in (0, 1] so the logarithm is finite.
        const double u1 = 1.0 - rng.uniform01();
        const double u2 = rng.uniform01();
        value = spec.mean + spec.stddev * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
        break;
      }
      case InitKind::Constant:
        value = spec.value;
        break;
    }
    tensor.store(tensor.offset_of(index), value);
  });
}

}  // namespace aixray
