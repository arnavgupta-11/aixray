# Runs `aixray <COMMAND> <MANIFEST> [EXTRA_ARGS]` and checks its exit code and output.
#   COMMAND      subcommand (optional, default: validate)
#   AIXRAY_EXE   path to the aixray executable (required)
#   MANIFEST     manifest to validate (required)
#   EXPECT_EXIT  expected exit code (required)
#   EXPECT_CODE  diagnostic code that must appear in the output (optional)
#   EXPECT_TEXT  other text that must appear in the output (optional)
#   EXTRA_ARGS   one extra command-line argument (optional)

if(NOT DEFINED COMMAND)
  set(COMMAND validate)
endif()
set(_args ${COMMAND} ${MANIFEST})
if(DEFINED EXTRA_ARGS)
  list(APPEND _args ${EXTRA_ARGS})
endif()

execute_process(
  COMMAND ${AIXRAY_EXE} ${_args}
  RESULT_VARIABLE _exit
  OUTPUT_VARIABLE _stdout
  ERROR_VARIABLE _stderr)
set(_output "${_stdout}${_stderr}")

if(NOT _exit EQUAL EXPECT_EXIT)
  message(FATAL_ERROR "expected exit code ${EXPECT_EXIT}, got '${_exit}'\n--- output ---\n${_output}")
endif()
if(DEFINED EXPECT_CODE)
  string(FIND "${_output}" "${EXPECT_CODE}" _pos)
  if(_pos EQUAL -1)
    message(FATAL_ERROR "expected diagnostic ${EXPECT_CODE} in output\n--- output ---\n${_output}")
  endif()
endif()
if(DEFINED EXPECT_TEXT)
  string(FIND "${_output}" "${EXPECT_TEXT}" _pos)
  if(_pos EQUAL -1)
    message(FATAL_ERROR "expected '${EXPECT_TEXT}' in output\n--- output ---\n${_output}")
  endif()
endif()
