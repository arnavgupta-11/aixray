# End-to-end workflow over result files:
# run -> compare saved runs -> benchmark x2 -> regression -> report (every format).
#   AIXRAY_EXE, SOURCE_DIR, WORK_DIR

file(REMOVE_RECURSE ${WORK_DIR})
file(MAKE_DIRECTORY ${WORK_DIR})
set(M ${SOURCE_DIR}/examples/valid/matmul_relu.json)

function(step expected)
  execute_process(COMMAND ${AIXRAY_EXE} ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL expected)
    message(FATAL_ERROR "aixray ${ARGN}\nexpected exit ${expected}, got ${rc}\n${out}${err}")
  endif()
endfunction()

step(0 run ${M} --output=${WORK_DIR}/ref.json)
step(0 run ${M} --backend=cpu-fast --output=${WORK_DIR}/fast.json)
step(0 run ${M} --inject=perturb --output=${WORK_DIR}/bad.json)
step(0 compare ${M} --reference-run=${WORK_DIR}/ref.json --candidate-run=${WORK_DIR}/fast.json)
step(1 compare ${M} --reference-run=${WORK_DIR}/ref.json --candidate-run=${WORK_DIR}/bad.json
     --output=${WORK_DIR}/compare.json --save-failure=${WORK_DIR}/failures)
if(NOT EXISTS ${WORK_DIR}/failures/matmul_relu_example-seed42/manifest.json)
  message(FATAL_ERROR "--save-failure did not write a manifest")
endif()
step(1 compare ${WORK_DIR}/failures/matmul_relu_example-seed42/manifest.json --inject=perturb)
step(0 benchmark ${M} --warmup=1 --iterations=10 --output=${WORK_DIR}/bench1.json)
step(0 benchmark ${M} --warmup=1 --iterations=10 --output=${WORK_DIR}/bench2.json)
step(0 regression --baseline=${WORK_DIR}/bench1.json --current=${WORK_DIR}/bench1.json --output=${WORK_DIR}/regression.json)
step(0 fuzz ${M} --cases=10 --output=${WORK_DIR}/fuzz.json)
foreach(doc ref compare bench1 regression fuzz)
  step(0 report ${WORK_DIR}/${doc}.json --output=${WORK_DIR}/${doc}.md)
endforeach()
step(1 report ${M})
