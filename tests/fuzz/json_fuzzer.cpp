// Fuzz target for the JSON reader and the manifest validator.
//
// With Clang: cmake -DAIXRAY_BUILD_FUZZERS=ON -DCMAKE_CXX_COMPILER=clang++
//             -DAIXRAY_SANITIZE=address,undefined
//   then:     ./aixray_json_fuzzer tests/fuzz/corpus
// Without libFuzzer the same binary replays the files given as arguments.

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

#include "aixray/execution.hpp"
#include "aixray/json.hpp"
#include "aixray/manifest.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  const std::string_view text(reinterpret_cast<const char*>(data), size);
  auto parsed = aixray::json::parse(text);
  if (parsed.value) (void)aixray::json::quote(parsed.value->text);
  auto manifest = aixray::parse_manifest(text);
  if (manifest.workload) {
    aixray::Diagnostics d;
    aixray::validate_workload(*manifest.workload, nullptr, d);
  }
  return 0;
}

#ifdef AIXRAY_FUZZ_STANDALONE
int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    std::ifstream in(argv[i], std::ios::binary);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string data = buffer.str();
    LLVMFuzzerTestOneInput(reinterpret_cast<const std::uint8_t*>(data.data()), data.size());
  }
  std::cout << "replayed " << (argc - 1) << " input(s)\n";
  return 0;
}
#endif
