# GoogleTest: use an installed copy if one is available, otherwise fetch a pinned release.
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  set(_aixray_gtest_system "")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
    set(_aixray_gtest_system SYSTEM)
  endif()
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    # v1.15.2, pinned by commit: git verifies every object against this hash,
    # so a moved tag cannot change what is built. (Shallow clones need a tag
    # or branch name, so this is a full clone.)
    GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59
    ${_aixray_gtest_system})
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(aixray_unit_tests
  unit/test_json.cpp
  unit/test_tensor.cpp
  unit/test_graph.cpp
  unit/test_manifest_parser.cpp
  unit/test_diagnostic_codes.cpp
  unit/test_contracts.cpp
  unit/test_random.cpp
  unit/test_cpu_backend.cpp
  unit/test_execution.cpp
  unit/test_differential.cpp)
target_link_libraries(aixray_unit_tests PRIVATE aixray_core GTest::gtest_main)
target_compile_definitions(aixray_unit_tests PRIVATE AIXRAY_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if(NOT MSVC)
  target_compile_options(aixray_unit_tests PRIVATE -Wall -Wextra)
endif()
if(TARGET aixray_example_plugin)
  add_dependencies(aixray_unit_tests aixray_example_plugin)
  target_compile_definitions(aixray_unit_tests PRIVATE AIXRAY_EXAMPLE_PLUGIN="$<TARGET_FILE:aixray_example_plugin>")
endif()
add_test(NAME unit COMMAND aixray_unit_tests)

# CLI integration tests.
#   examples/valid/*.json          must validate with exit code 0.
#   examples/invalid/AXR-NNN_*.json must fail with exit code 1 and report AXR-NNN.
set(_run_cli ${CMAKE_CURRENT_SOURCE_DIR}/integration/run_cli.cmake)

file(GLOB _valid_manifests CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/examples/valid/*.json)
foreach(_manifest IN LISTS _valid_manifests)
  get_filename_component(_name ${_manifest} NAME_WE)
  add_test(NAME cli.valid.${_name}
    COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_manifest}
            -DEXPECT_EXIT=0 -P ${_run_cli})
endforeach()

file(GLOB _invalid_manifests CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/examples/invalid/*.json)
foreach(_manifest IN LISTS _invalid_manifests)
  get_filename_component(_name ${_manifest} NAME_WE)
  string(REGEX MATCH "^AXR-[0-9][0-9][0-9]" _code ${_name})
  if(NOT _code)
    message(FATAL_ERROR "Invalid example '${_name}.json' must be named AXR-NNN_<description>.json")
  endif()
  add_test(NAME cli.invalid.${_name}
    COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_manifest}
            -DEXPECT_EXIT=1 -DEXPECT_CODE=${_code} -P ${_run_cli})
endforeach()

# The JSON output mode must also work and report the same failure.
add_test(NAME cli.json_output
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray>
          -DMANIFEST=${PROJECT_SOURCE_DIR}/examples/invalid/AXR-210_cycle.json
          -DEXTRA_ARGS=--format=json -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-210
          -DEXPECT_TEXT=\"valid\":false -P ${_run_cli})
foreach(_manifest IN LISTS _valid_manifests)
  get_filename_component(_name ${_manifest} NAME_WE)
  add_test(NAME cli.run.${_name}
    COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_manifest}
            -DCOMMAND=run -DEXPECT_EXIT=0 -DEXPECT_TEXT=checksum -P ${_run_cli})
endforeach()
add_test(NAME cli.run_unknown_backend
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray>
          -DMANIFEST=${PROJECT_SOURCE_DIR}/examples/valid/matmul_relu.json
          -DCOMMAND=run -DEXTRA_ARGS=--backend=nope -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-401 -P ${_run_cli})

# Cross-check of the CPU backend against NumPy (needs Python 3 with numpy and pytest).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy, pytest"
                  RESULT_VARIABLE _py_deps OUTPUT_QUIET ERROR_QUIET)
  if(_py_deps EQUAL 0)
    add_test(NAME python.cpu_reference
      COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/python/tests)
    set_tests_properties(python.cpu_reference PROPERTIES ENVIRONMENT "AIXRAY_EXE=$<TARGET_FILE:aixray>")
  else()
    message(STATUS "AIXRay: numpy/pytest not found; skipping the NumPy cross-check test")
  endif()
endif()

# Differential testing, fuzzing and the full result-file workflow.
set(_examples ${PROJECT_SOURCE_DIR}/examples/valid)
add_test(NAME cli.compare_pass
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_examples}/mlp_block.json
          -DCOMMAND=compare -DEXPECT_EXIT=0 -DEXPECT_TEXT=PASS -P ${_run_cli})
add_test(NAME cli.compare_injected_fault
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_examples}/mlp_block.json
          -DCOMMAND=compare -DEXTRA_ARGS=--inject=perturb -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-506 -P ${_run_cli})
add_test(NAME cli.fuzz_finds_remainder_bug
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_examples}/matmul_relu.json
          -DCOMMAND=fuzz -DEXTRA_ARGS=--inject=remainder-bug -DEXPECT_EXIT=1 -DEXPECT_TEXT=minimized -P ${_run_cli})
# Non-finite tolerances would make every comparison pass; they are usage errors.
foreach(_bad inf nan -1 -0 1e999 abc)
  add_test(NAME cli.rejects_tolerance_${_bad}
    COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_examples}/matmul_relu.json
            -DCOMMAND=compare -DEXTRA_ARGS=--atol=${_bad} -DEXPECT_EXIT=2 -P ${_run_cli})
endforeach()
# Counts that do not fit in an int would silently wrap; they are usage errors.
foreach(_case "fuzz;--cases=4294967297" "benchmark;--iterations=4294967297" "benchmark;--warmup=2147483648"
        "compare;--repeat=4294967297")
  list(GET _case 0 _cmd)
  list(GET _case 1 _arg)
  string(REGEX REPLACE "^--([a-z]+)=.*" "\\1" _name "${_arg}")
  add_test(NAME cli.rejects_huge_${_cmd}_${_name}
    COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_examples}/matmul_relu.json
            -DCOMMAND=${_cmd} -DEXTRA_ARGS=${_arg} -DEXPECT_EXIT=2 -P ${_run_cli})
endforeach()
add_test(NAME cli.workflow
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
          -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/workflow -P ${CMAKE_CURRENT_SOURCE_DIR}/integration/workflow.cmake)

# Regression fixtures: minimized failures that must keep being detected.
set(_fixtures ${CMAKE_CURRENT_SOURCE_DIR}/regression)
add_test(NAME regression.remainder_bug_detected
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_fixtures}/remainder_bug_k1.json
          -DCOMMAND=compare -DEXTRA_ARGS=--inject=remainder-bug -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-501 -P ${_run_cli})
add_test(NAME regression.remainder_bug_absent_in_reference_kernels
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_fixtures}/remainder_bug_k1.json
          -DCOMMAND=compare -DEXTRA_ARGS=--inject=none -DEXPECT_EXIT=0 -P ${_run_cli})
add_test(NAME regression.layernorm_cancellation_in_cpu_fast
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray> -DMANIFEST=${_fixtures}/layernorm_large_mean.json
          -DCOMMAND=compare -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-501 -P ${_run_cli})

# JSON reader fuzz target, replaying the seed corpus.
file(GLOB _corpus CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fuzz/corpus/*)
add_test(NAME fuzz.json_corpus COMMAND aixray_json_fuzzer ${_corpus})

add_test(NAME cli.missing_file
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray>
          -DMANIFEST=${PROJECT_SOURCE_DIR}/examples/does_not_exist.json
          -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-001 -P ${_run_cli})
