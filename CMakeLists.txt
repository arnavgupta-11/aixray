cmake_minimum_required(VERSION 3.21)

project(aixray
  VERSION 0.0.2
  DESCRIPTION "Portable AI workload validation, differential testing, fuzzing, and performance regression diagnosis"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AIXRAY_BUILD_TESTS "Build the AIXRay test suite" ${PROJECT_IS_TOP_LEVEL})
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
  src/executor/execution_engine.cpp
  src/reporting/run_report.cpp)
add_library(aixray::core ALIAS aixray_core)
target_include_directories(aixray_core PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_compile_features(aixray_core PUBLIC cxx_std_20)
target_link_libraries(aixray_core PRIVATE aixray_warnings)
target_compile_definitions(aixray_core PRIVATE
  AIXRAY_VERSION="${PROJECT_VERSION}"
  AIXRAY_BUILD_TYPE="$<IF:$<CONFIG:>,unspecified,$<CONFIG>>")

add_executable(aixray src/cli/main.cpp)
target_link_libraries(aixray PRIVATE aixray_core aixray_warnings)
target_compile_definitions(aixray PRIVATE AIXRAY_VERSION="${PROJECT_VERSION}")

if(AIXRAY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
