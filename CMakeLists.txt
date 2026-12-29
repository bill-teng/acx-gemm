cmake_minimum_required(VERSION 3.25)
project(vp815 NONE)
enable_testing()
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
find_program(VERILATOR verilator)
# The tests and simulations import the acx module from the host folder of this build.
set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
set(ACX_PYTHON ON)
add_subdirectory(host)
set(NUM_TC "32" CACHE STRING "Number of Tensor Cores (1, 8, 16, or 32)")
set_property(CACHE NUM_TC PROPERTY STRINGS 1 8 16 32)
if(NOT NUM_TC MATCHES "^(1|8|16|32)$")
  message(FATAL_ERROR "NUM_TC must be 1, 8, 16, or 32")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/num_tc.txt" "${NUM_TC}\n")
set(SIM "verilator" CACHE STRING "cocotb simulator for every simulation target")
include(cmake/CPM.cmake)
include(cmake/XLS.cmake)
include(cmake/Sim.cmake)

# Each file starts with the macros that select its variant of gemm.v.in, so tools need no extra flags.
function(configure_gemm output)
  list(TRANSFORM ARGN PREPEND "`define GEMM_")
  list(TRANSFORM ARGN APPEND "\n")
  list(JOIN ARGN "" GEMM_DEFINES)
  configure_file(rtl/gemm.v.in "${output}" @ONLY)
endfunction()

set(rtl "${CMAKE_BINARY_DIR}/rtl")
function(dslx file)
  get_filename_component(top "${file}" NAME_WE)
  xls_compile(SOURCE "${file}" OUTPUT "${rtl}/${top}.sv")
  add_custom_target(${top} ALL DEPENDS "${rtl}/${top}.sv")
endfunction()
dslx(dslx/smoke.x)
dslx(dslx/math/mac.x)
add_test(NAME arithmetic COMMAND "${XLS_BIN}/dslx_interpreter_main" "${CMAKE_SOURCE_DIR}/dslx/math/mac.x")
add_sim(NAME smoke TOP smoke MODULE check_smoke RTL_DIR "${rtl}"
  SOURCES "${rtl}/smoke.sv" VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS smoke)
add_sim(NAME mac TOP mac MODULE check_mac RTL_DIR "${rtl}"
  SOURCES "${rtl}/mac.sv" VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS mac)
dslx(dslx/core/engine.x)
configure_gemm("${rtl}/gemm.sv")
add_custom_target(gemm ALL DEPENDS "${rtl}/gemm.sv" mac engine)
add_sim(NAME gemm TOP gemm MODULE check_gemm RTL_DIR "${rtl}"
  SOURCES "${rtl}/gemm.sv" "${rtl}/engine.sv" "${rtl}/mac.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS gemm)
add_test(NAME reference COMMAND "${Python3_EXECUTABLE}" -m pytest -q tests
  -o "pythonpath='${CMAKE_BINARY_DIR}/host'" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
add_test(NAME controller COMMAND "${XLS_BIN}/dslx_interpreter_main" "--dslx_path=${CMAKE_SOURCE_DIR}/dslx/core"
  "${CMAKE_SOURCE_DIR}/dslx/core/engine.x")

set(AXI_PORTS 4 CACHE STRING "Independent GEMM engines with AXI4 masters")
if(NOT AXI_PORTS MATCHES "^([1-9]|1[0-6])$")
  message(FATAL_ERROR "AXI_PORTS must be 1..16")
endif()
file(GLOB export_scripts "${CMAKE_SOURCE_DIR}/fpga/vp815/*")
set(MAC_STAGES 4 CACHE STRING "Clocked XLS arithmetic stages for synthesis")
set(VENDOR_MAC "" CACHE FILEPATH "Optional self-contained clocked vendor MAC Verilog")
set(clocked "${CMAKE_BINARY_DIR}/clocked")
set(clocked_rtl "${clocked}/gemm.sv" "${clocked}/engine.sv" "${clocked}/mac.sv")

xls_compile(SOURCE dslx/core/engine.x OUTPUT "${clocked}/engine.sv" TOP scheduled)
xls_compile(SOURCE dslx/math/mac.x OUTPUT "${clocked}/mac.sv" PIPELINE_STAGES ${MAC_STAGES})
configure_gemm("${clocked}/gemm.sv" CLOCKED)
add_custom_target(pipeline DEPENDS ${clocked_rtl})

function(export_array name dir template)
  configure_file("rtl/${template}.v.in" "${dir}/array.sv" @ONLY)
  cmake_parse_arguments(E "" "COMMENT" "COPY;RTL;LINT_ARGS" ${ARGN})
  if(VERILATOR)
    set(lint COMMAND "${VERILATOR}" --lint-only ${E_LINT_ARGS} --top-module gemm_array ${E_RTL} ${E_COPY})
  endif()
  add_custom_command(
    OUTPUT "${dir}/.stamp"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${export_scripts} ${E_COPY} "${dir}"
    ${lint}
    COMMAND "${CMAKE_COMMAND}" -E touch "${dir}/.stamp"
    DEPENDS ${export_scripts} ${E_COPY} ${E_RTL}
    COMMENT "${E_COMMENT}"
    VERBATIM)
  add_custom_target(${name} ALL DEPENDS "${dir}/.stamp")
  add_dependencies(${name} pipeline)
endfunction()

set(export_dir "${CMAKE_BINARY_DIR}/handoff")
export_array(handoff "${export_dir}" array
  RTL "${export_dir}/array.sv" COPY ${clocked_rtl} LINT_ARGS -Wno-fatal
  COMMENT "Exporting the synthesis handoff")

add_sim(NAME gemm_array TOP gemm_array MODULE check_gemm_array RTL_DIR "${rtl}"
  SOURCES "${export_dir}/array.sv" ${clocked_rtl}
  VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS handoff pipeline)
add_sim(NAME clocked TOP gemm MODULE check_gemm RTL_DIR "${clocked}"
  SOURCES ${clocked_rtl} VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS pipeline)
if(VENDOR_MAC)
  add_sim(NAME vendor TOP gemm MODULE check_gemm RTL_DIR "${CMAKE_BINARY_DIR}/vendor"
    SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${VENDOR_MAC}"
    VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS pipeline EXCLUDE_FROM_ALL)
  add_custom_target(vendor_check
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q "sim/test_sim.py::test_vendor"
      --build-dir "${CMAKE_BINARY_DIR}"
    DEPENDS sim_vendor
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    VERBATIM)
endif()

# Each TC has two weight NAPs. One DDR4 Direct Connect master serves all TCs.
set(tc_dir "${CMAKE_BINARY_DIR}/tc${NUM_TC}")
xls_compile(SOURCE dslx/core/engine.x OUTPUT "${tc_dir}/engine.sv" TOP tc_engine)
xls_compile(SOURCE dslx/core/fabric.x OUTPUT "${tc_dir}/fabric.sv")
xls_compile(SOURCE dslx/core/ddr4_arbiter.x OUTPUT "${tc_dir}/ddr4_arbiter.sv")
configure_gemm("${tc_dir}/gemm.sv" CLOCKED TC)
set(tc_rtl "${tc_dir}/array.sv" "${tc_dir}/fabric.sv" "${tc_dir}/ddr4_arbiter.sv" "${tc_dir}/gemm.sv" "${tc_dir}/engine.sv")
export_array(tc${NUM_TC} "${tc_dir}" tc_array
  RTL ${tc_rtl} COPY "${clocked}/mac.sv"
  COMMENT "Linting the TC${NUM_TC} array")
add_sim(NAME tc${NUM_TC} TOP gemm_array MODULE check_tc RTL_DIR "${tc_dir}" TEST test_tc
  SOURCES ${tc_rtl} "${clocked}/mac.sv"
  VERILATOR_ARGS --no-public-flat-rw --public-depth 1
  TARGET_DEPENDS tc${NUM_TC})
