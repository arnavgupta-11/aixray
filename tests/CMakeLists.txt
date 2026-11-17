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
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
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
  unit/test_diagnostic_codes.cpp)
target_link_libraries(aixray_unit_tests PRIVATE aixray_core GTest::gtest_main)
target_compile_definitions(aixray_unit_tests PRIVATE AIXRAY_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if(NOT MSVC)
  target_compile_options(aixray_unit_tests PRIVATE -Wall -Wextra)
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
add_test(NAME cli.missing_file
  COMMAND ${CMAKE_COMMAND} -DAIXRAY_EXE=$<TARGET_FILE:aixray>
          -DMANIFEST=${PROJECT_SOURCE_DIR}/examples/does_not_exist.json
          -DEXPECT_EXIT=1 -DEXPECT_CODE=AXR-001 -P ${_run_cli})
