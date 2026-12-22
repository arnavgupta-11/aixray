cmake_minimum_required(VERSION 3.21)

project(aixray
  VERSION 0.1.0
  DESCRIPTION "Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AIXRAY_BUILD_TESTS "Build the AIXRay test suite" ${PROJECT_IS_TOP_LEVEL})
option(AIXRAY_BUILD_EXAMPLES "Build the example backend plugin" ON)
option(AIXRAY_BUILD_FUZZERS "Build the libFuzzer target for the JSON reader (Clang)" OFF)
option(AIXRAY_WARNINGS_AS_ERRORS "Treat compiler warnings in AIXRay sources as errors" OFF)
set(AIXRAY_SANITIZE "" CACHE STRING "Comma-separated sanitizers to enable, e.g. address,undefined")

if(AIXRAY_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "AIXRAY_SANITIZE is only supported with GCC and Clang")
  endif()
  add_compile_options(-fsanitize=${AIXRAY_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${AIXRAY_SANITIZE})
endif()

# Warning flags applied to AIXRay's own targets only (not to third-party code).
add_library(aixray_warnings INTERFACE)
if(MSVC)
  target_compile_options(aixray_warnings INTERFACE /W4 /permissive-)
  if(AIXRAY_WARNINGS_AS_ERRORS)
    target_compile_options(aixray_warnings INTERFACE /WX)
  endif()
else()
  target_compile_options(aixray_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wnon-virtual-dtor
    -Wold-style-cast -Woverloaded-virtual -Wnull-dereference -Wimplicit-fallthrough)
  if(AIXRAY_WARNINGS_AS_ERRORS)
    target_compile_options(aixray_warnings INTERFACE -Werror)
  endif()
endif()

add_library(aixray_core
  src/core/json.cpp
  src/core/text.cpp
  src/core/tensor.cpp
  src/core/operation.cpp
  src/core/graph.cpp
  src/core/host_tensor.cpp
  src/core/random.cpp
  src/core/environment.cpp
  src/diagnostics/diagnostics.cpp
  src/parser/manifest_parser.cpp
  src/validator/contract_validator.cpp
  src/backend/backend.cpp
  src/backend/cpu/cpu_backend.cpp
  src/backend/cpu/fast_backend.cpp
  src/backend/mock/mock_backend.cpp
  src/backend/plugin_loader.cpp
  src/executor/execution_engine.cpp
  src/parser/manifest_writer.cpp
  src/comparison/comparison.cpp
  src/fuzzing/fuzzer.cpp
  src/profiling/benchmark.cpp
  src/reporting/run_report.cpp
  src/reporting/markdown_report.cpp)
add_library(aixray::core ALIAS aixray_core)
target_include_directories(aixray_core PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_compile_features(aixray_core PUBLIC cxx_std_20)
target_link_libraries(aixray_core PRIVATE aixray_warnings PUBLIC ${CMAKE_DL_LIBS})
# Position-independent so backend plugins can link the core.
set_target_properties(aixray_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(aixray_core PRIVATE
  AIXRAY_VERSION="${PROJECT_VERSION}"
  AIXRAY_BUILD_TYPE="$<IF:$<CONFIG:>,unspecified,$<CONFIG>>")

add_executable(aixray
  src/cli/main.cpp
  src/cli/common.cpp
  src/cli/commands/validate.cpp
  src/cli/commands/run.cpp
  src/cli/commands/compare.cpp
  src/cli/commands/fuzz.cpp
  src/cli/commands/benchmark.cpp
  src/cli/commands/regression.cpp
  src/cli/commands/report.cpp
  src/cli/commands/backends.cpp)
target_link_libraries(aixray PRIVATE aixray_core aixray_warnings)
target_compile_definitions(aixray PRIVATE AIXRAY_VERSION="${PROJECT_VERSION}")

if(AIXRAY_BUILD_EXAMPLES)
  add_library(aixray_example_plugin MODULE examples/plugins/example_backend.cpp)
  target_link_libraries(aixray_example_plugin PRIVATE aixray_core aixray_warnings)
  set_target_properties(aixray_example_plugin PROPERTIES PREFIX "" OUTPUT_NAME "aixray_example_plugin"
                        CXX_VISIBILITY_PRESET hidden)
endif()

# JSON reader fuzz target. With Clang and AIXRAY_BUILD_FUZZERS=ON it links
# libFuzzer; otherwise it builds a driver that replays files given on the
# command line (used by CTest on the seed corpus).
add_executable(aixray_json_fuzzer tests/fuzz/json_fuzzer.cpp)
target_link_libraries(aixray_json_fuzzer PRIVATE aixray_core)
if(AIXRAY_BUILD_FUZZERS)
  target_compile_options(aixray_json_fuzzer PRIVATE -fsanitize=fuzzer)
  target_link_options(aixray_json_fuzzer PRIVATE -fsanitize=fuzzer)
else()
  target_compile_definitions(aixray_json_fuzzer PRIVATE AIXRAY_FUZZ_STANDALONE)
endif()

install(TARGETS aixray RUNTIME DESTINATION bin)

if(AIXRAY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
