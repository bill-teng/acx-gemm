cmake_minimum_required(VERSION 3.25)
project(vp815 NONE)
enable_testing()
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
find_program(VERILATOR verilator)
# The tests and simulations import the acx module from the host folder of this build.
set(Python_EXECUTABLE "${Python3_EXECUTABLE}")
set(ACX_PYTHON ON)
add_subdirectory(host)
set(SIM "verilator" CACHE STRING "cocotb simulator for every simulation target")
include(cmake/CPM.cmake)
include(cmake/XLS.cmake)
include(cmake/Sim.cmake)

# Each file starts with the macros that select its variant of gemm.v.in, so tools need no extra flags.
function(configure_gemm output)
  set(GEMM_DEFINES "")
  foreach(variant IN LISTS ARGN)
    string(APPEND GEMM_DEFINES "`define GEMM_${variant}\n")
  endforeach()
  configure_file(rtl/gemm.v.in "${output}" @ONLY)
endfunction()

set(rtl "${CMAKE_BINARY_DIR}/rtl")
function(dslx file)
  get_filename_component(top "${file}" NAME_WE)
  xls_compile(SOURCE "${file}" OUTPUT "${rtl}/${top}.sv")
  add_custom_target(${top} ALL DEPENDS "${rtl}/${top}.sv")
endfunction()
dslx(dslx/smoke.x)
dslx(dslx/math/lane.x)
add_test(NAME arithmetic COMMAND "${XLS_BIN}/dslx_interpreter_main" "${CMAKE_SOURCE_DIR}/dslx/math/lane.x")
add_sim(NAME smoke TOP smoke MODULE check_smoke RTL_DIR "${rtl}"
  SOURCES "${rtl}/smoke.sv" VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS smoke)
add_sim(NAME lane TOP lane MODULE check_lane RTL_DIR "${rtl}"
  SOURCES "${rtl}/lane.sv" VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS lane)
dslx(dslx/core/engine.x)
configure_gemm("${rtl}/gemm.sv")
add_custom_target(gemm ALL DEPENDS "${rtl}/gemm.sv" lane engine)
add_sim(NAME gemm TOP gemm MODULE check_gemm RTL_DIR "${rtl}"
  SOURCES "${rtl}/gemm.sv" "${rtl}/engine.sv" "${rtl}/lane.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS gemm)
add_test(NAME reference COMMAND "${Python3_EXECUTABLE}" -m pytest -q tests
  -o "pythonpath='${CMAKE_BINARY_DIR}/host'" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
add_test(NAME controller COMMAND "${XLS_BIN}/dslx_interpreter_main" "--dslx_path=${CMAKE_SOURCE_DIR}/dslx/core"
  "${CMAKE_SOURCE_DIR}/dslx/core/engine.x")

set(LANE_STAGES 4 CACHE STRING "Clocked XLS arithmetic stages for synthesis")
set(VENDOR_LANE "" CACHE FILEPATH "Optional self-contained clocked vendor lane Verilog")
set(clocked "${CMAKE_BINARY_DIR}/clocked")
xls_compile(SOURCE dslx/core/engine.x OUTPUT "${clocked}/engine.sv" TOP scheduled)
xls_compile(SOURCE dslx/math/lane.x OUTPUT "${clocked}/lane.sv" PIPELINE_STAGES ${LANE_STAGES})
configure_gemm("${clocked}/gemm.sv" CLOCKED)
add_custom_target(pipeline DEPENDS "${clocked}/engine.sv" "${clocked}/lane.sv" "${clocked}/gemm.sv")
add_sim(NAME clocked TOP gemm MODULE check_gemm RTL_DIR "${clocked}"
  SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${clocked}/lane.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS pipeline)
if(VENDOR_LANE)
  set(vendor_dir "${CMAKE_BINARY_DIR}/vendor")
  get_filename_component(vendor_lane "${VENDOR_LANE}" NAME)
  add_custom_command(
    OUTPUT "${vendor_dir}/${vendor_lane}" "${vendor_dir}/engine.sv" "${vendor_dir}/gemm.sv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${vendor_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${clocked}/engine.sv" "${clocked}/gemm.sv" "${vendor_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${VENDOR_LANE}" "${vendor_dir}/${vendor_lane}"
    DEPENDS pipeline "${clocked}/engine.sv" "${clocked}/gemm.sv" "${VENDOR_LANE}" VERBATIM)
  add_sim(NAME vendor TOP gemm MODULE check_gemm RTL_DIR "${vendor_dir}"
    SOURCES "${vendor_dir}/gemm.sv" "${vendor_dir}/engine.sv" "${vendor_dir}/${vendor_lane}"
    VERILATOR_ARGS -Wno-fatal
    DEPENDS "${vendor_dir}/gemm.sv" "${vendor_dir}/engine.sv" "${vendor_dir}/${vendor_lane}"
    EXCLUDE_FROM_ALL)
  add_dependencies(sim_vendor pipeline)
  add_custom_target(vendor_check
    COMMAND "${CMAKE_COMMAND}" -E env "BUILD_DIR=${CMAKE_BINARY_DIR}"
      "${Python3_EXECUTABLE}" -m pytest -q "sim/test_sim.py::test_vendor"
    DEPENDS sim_vendor
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    VERBATIM)
endif()
