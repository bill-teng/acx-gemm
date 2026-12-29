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
set(TILE_ROWS 64 CACHE STRING "Rows of A that use the weights in an engine's buffer before it replaces them (1..64)")
if(NOT TILE_ROWS MATCHES "^([1-9]|[1-5][0-9]|6[0-4])$")
  message(FATAL_ERROR "TILE_ROWS must be 1..64")
endif()
set(BUFFER_BANKS 2 CACHE STRING "Banks of each buffer. With 2, one fills while the other is in use")
set_property(CACHE BUFFER_BANKS PROPERTY STRINGS 1 2)
if(NOT BUFFER_BANKS MATCHES "^[12]$")
  message(FATAL_ERROR "BUFFER_BANKS must be 1 or 2")
endif()
set(COMBINE_WRITES 1 CACHE STRING "1 merges values of C that are next to each other into one write")
set_property(CACHE COMBINE_WRITES PROPERTY STRINGS 0 1)
if(NOT COMBINE_WRITES MATCHES "^[01]$")
  message(FATAL_ERROR "COMBINE_WRITES must be 0 or 1")
endif()
set(MERGE_WRITES 0 CACHE STRING "1 generates a DDR4 arbiter that merges the writes of different pairs to one line")
set_property(CACHE MERGE_WRITES PROPERTY STRINGS 0 1)
if(NOT MERGE_WRITES MATCHES "^[01]$")
  message(FATAL_ERROR "MERGE_WRITES must be 0 or 1")
endif()
set(MAC_STAGES 4 CACHE STRING "Clocked XLS arithmetic stages for synthesis")
# The simulations read these to know what traffic and speed to expect.
file(CONFIGURE OUTPUT settings.json CONTENT [[
{"num_tc": @NUM_TC@, "tile_rows": @TILE_ROWS@, "buffer_banks": @BUFFER_BANKS@, "combine_writes": @COMBINE_WRITES@, "merge_writes": @MERGE_WRITES@, "mac_stages": @MAC_STAGES@}
]] @ONLY)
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
foreach(module engine fabric ddr4_arbiter)
  add_test(NAME ${module} COMMAND "${XLS_BIN}/dslx_interpreter_main" "--dslx_path=${CMAKE_SOURCE_DIR}/dslx/core"
    "${CMAKE_SOURCE_DIR}/dslx/core/${module}.x")
endforeach()

set(AXI_PORTS 4 CACHE STRING "Independent GEMM engines with AXI4 masters")
if(NOT AXI_PORTS MATCHES "^([1-9]|1[0-6])$")
  message(FATAL_ERROR "AXI_PORTS must be 1..16")
endif()
set(export_dir "${CMAKE_BINARY_DIR}/handoff")
configure_file(rtl/array.v.in "${export_dir}/array.sv" @ONLY)
file(GLOB export_scripts "${CMAKE_SOURCE_DIR}/fpga/vp815/*")
set(export_stamp "${export_dir}/.stamp")
set(VENDOR_MAC "" CACHE FILEPATH "Optional self-contained clocked vendor MAC Verilog")
set(clocked "${CMAKE_BINARY_DIR}/clocked")
if(VERILATOR)
  set(HANDOFF_LINT COMMAND "${VERILATOR}" --lint-only -Wno-fatal --top-module gemm_array
    "${export_dir}/array.sv" "${export_dir}/gemm.sv" "${export_dir}/mac.sv" "${export_dir}/engine.sv")
endif()
add_custom_command(
  OUTPUT "${export_stamp}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${export_dir}"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${export_scripts} "${export_dir}"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${clocked}/mac.sv" "${clocked}/engine.sv" "${clocked}/gemm.sv" "${export_dir}"
  ${HANDOFF_LINT}
  COMMAND "${CMAKE_COMMAND}" -E touch "${export_stamp}"
  DEPENDS ${export_scripts} "${export_dir}/array.sv" "${clocked}/mac.sv" "${clocked}/engine.sv" "${clocked}/gemm.sv"
  COMMENT "Exporting the synthesis handoff"
  VERBATIM)
add_custom_target(handoff ALL DEPENDS "${export_stamp}")

xls_compile(SOURCE dslx/core/engine.x OUTPUT "${clocked}/engine.sv")
xls_compile(SOURCE dslx/math/mac.x OUTPUT "${clocked}/mac.sv" PIPELINE_STAGES ${MAC_STAGES})
configure_gemm("${clocked}/gemm.sv" CLOCKED)
add_custom_target(pipeline DEPENDS "${clocked}/engine.sv" "${clocked}/mac.sv" "${clocked}/gemm.sv")
add_dependencies(handoff pipeline)
add_sim(NAME gemm_array TOP gemm_array MODULE check_gemm_array RTL_DIR "${rtl}"
  SOURCES "${export_dir}/array.sv" "${clocked}/engine.sv" "${clocked}/mac.sv" "${clocked}/gemm.sv"
  VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS handoff pipeline)
add_sim(NAME clocked TOP gemm MODULE check_gemm RTL_DIR "${clocked}"
  SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${clocked}/mac.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS pipeline)
set(uneven "${CMAKE_BINARY_DIR}/uneven_mac")
xls_compile(SOURCE dslx/math/mac.x OUTPUT "${uneven}/fixed_mac.sv" MODULE fixed_mac TOP mac
  PIPELINE_STAGES ${MAC_STAGES})
add_custom_target(fixed_mac DEPENDS "${uneven}/fixed_mac.sv")
add_sim(NAME uneven_mac TOP gemm MODULE check_gemm RTL_DIR "${uneven}"
  SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${uneven}/fixed_mac.sv" sim/uneven_mac.sv
  VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS pipeline fixed_mac)
if(VENDOR_MAC)
  set(vendor_dir "${CMAKE_BINARY_DIR}/vendor")
  get_filename_component(vendor_mac "${VENDOR_MAC}" NAME)
  add_custom_command(
    OUTPUT "${vendor_dir}/${vendor_mac}" "${vendor_dir}/engine.sv" "${vendor_dir}/gemm.sv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${vendor_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${clocked}/engine.sv" "${clocked}/gemm.sv" "${vendor_dir}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${VENDOR_MAC}" "${vendor_dir}/${vendor_mac}"
    DEPENDS pipeline "${clocked}/engine.sv" "${clocked}/gemm.sv" "${VENDOR_MAC}" VERBATIM)
  add_sim(NAME vendor TOP gemm MODULE check_gemm RTL_DIR "${vendor_dir}"
    SOURCES "${vendor_dir}/gemm.sv" "${vendor_dir}/engine.sv" "${vendor_dir}/${vendor_mac}"
    VERILATOR_ARGS -Wno-fatal
    DEPENDS "${vendor_dir}/gemm.sv" "${vendor_dir}/engine.sv" "${vendor_dir}/${vendor_mac}"
    EXCLUDE_FROM_ALL)
  add_dependencies(sim_vendor pipeline)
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
# The arbiter that merges writes is a top of its own, so that the other one has none of its hardware.
if(MERGE_WRITES)
  set(DC_TOP merging_ddr4_arbiter)
  set(DC_STATE_BITS 5134)
else()
  set(DC_TOP ddr4_arbiter)
  set(DC_STATE_BITS 3406)
endif()
xls_compile(SOURCE dslx/core/ddr4_arbiter.x OUTPUT "${tc_dir}/ddr4_arbiter.sv" TOP ${DC_TOP})
configure_gemm("${tc_dir}/gemm.sv" CLOCKED)
configure_file(rtl/tc_array.v.in "${tc_dir}/array.sv" @ONLY)
set(tc_rtl "${tc_dir}/array.sv" "${tc_dir}/fabric.sv" "${tc_dir}/ddr4_arbiter.sv" "${tc_dir}/gemm.sv" "${tc_dir}/engine.sv")
# Verilator sees loops between the routers because each has one wide output for unrelated signals.
set(tc_flags -Wno-UNOPTFLAT)
if(VERILATOR)
  set(TC_LINT COMMAND "${VERILATOR}" --lint-only ${tc_flags} --top-module gemm_array
    ${tc_rtl} "${tc_dir}/mac.sv")
endif()
add_custom_command(
  OUTPUT "${tc_dir}/.stamp"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${tc_dir}"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${export_scripts} "${tc_dir}"
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${clocked}/mac.sv" "${tc_dir}"
  ${TC_LINT}
  COMMAND "${CMAKE_COMMAND}" -E touch "${tc_dir}/.stamp"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  DEPENDS ${export_scripts} "${clocked}/mac.sv" ${tc_rtl}
  COMMENT "Linting the TC${NUM_TC} array"
  VERBATIM)
add_custom_target(tc${NUM_TC} ALL DEPENDS "${tc_dir}/.stamp")
add_dependencies(tc${NUM_TC} pipeline)
add_sim(NAME tc${NUM_TC} TOP gemm_array MODULE check_tc RTL_DIR "${tc_dir}" TEST test_tc
  SOURCES ${tc_rtl} "${clocked}/mac.sv"
  VERILATOR_ARGS ${tc_flags} --no-public-flat-rw --public-depth 1
  TARGET_DEPENDS tc${NUM_TC})
