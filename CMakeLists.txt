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

# mac.sv is the rtl/mac.v.in wrapper followed by the XLS module, in one file that can be copied
# alone. Extra arguments go to xls_compile, and PIPELINE_STAGES selects the clocked wrapper.
function(compile_mac dir)
  set(MAC_DEFINES "")
  if(ARGN)
    set(MAC_DEFINES "`define MAC_CLOCKED\n")
  endif()
  configure_file(rtl/mac.v.in "${dir}/mac_wrapper.sv" @ONLY)
  xls_compile(SOURCE dslx/math/mac.x OUTPUT "${dir}/mac_fabric.sv" MODULE mac_fabric ${ARGN})
  add_custom_command(
    OUTPUT "${dir}/mac.sv"
    COMMAND "${CMAKE_COMMAND}" -E cat "${dir}/mac_wrapper.sv" "${dir}/mac_fabric.sv" > "${dir}/mac.sv"
    DEPENDS "${dir}/mac_wrapper.sv" "${dir}/mac_fabric.sv"
    VERBATIM)
endfunction()
compile_mac("${rtl}")
add_custom_target(mac ALL DEPENDS "${rtl}/mac.sv")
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

set(MAC_STAGES 2 CACHE STRING "Clocked XLS stages of the MAC logic between the MLP72 macros")
set(VENDOR_MAC "" CACHE FILEPATH "Optional self-contained clocked vendor MAC Verilog")
set(clocked "${CMAKE_BINARY_DIR}/clocked")
xls_compile(SOURCE dslx/core/engine.x OUTPUT "${clocked}/engine.sv" TOP scheduled)
# The macros register both ends of this logic.
compile_mac("${clocked}" PIPELINE_STAGES ${MAC_STAGES} NO_END_REGISTERS)
configure_gemm("${clocked}/gemm.sv" CLOCKED)
add_custom_target(pipeline DEPENDS "${clocked}/engine.sv" "${clocked}/mac.sv" "${clocked}/gemm.sv")
add_sim(NAME clocked TOP gemm MODULE check_gemm RTL_DIR "${clocked}"
  SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${clocked}/mac.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS pipeline)
add_sim(NAME mac_clocked TOP mac MODULE check_mac RTL_DIR "${clocked}"
  SOURCES "${clocked}/mac.sv" VERILATOR_ARGS -Wno-fatal TARGET_DEPENDS pipeline)
if(VERILATOR)
  # The elaborated clocked MAC, in which test_primitives looks for the MLP72 macros.
  add_custom_command(
    OUTPUT "${clocked}/mac.json"
    COMMAND "${VERILATOR}" --json-only -fno-inline -Wno-fatal --top-module mac
      "-I${CMAKE_SOURCE_DIR}/sim/acx" --Mdir "${clocked}/mac_json"
      --json-only-output "${clocked}/mac.json" "${clocked}/mac.sv"
    DEPENDS "${clocked}/mac.sv"
    VERBATIM)
  add_custom_target(mac_json ALL DEPENDS "${clocked}/mac.json")
  add_dependencies(mac_json pipeline)
  add_test(NAME primitives COMMAND "${CMAKE_COMMAND}" -E env "BUILD_DIR=${CMAKE_BINARY_DIR}"
    "${Python3_EXECUTABLE}" -m pytest -q sim/test_sim.py::test_primitives WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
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
    COMMAND "${CMAKE_COMMAND}" -E env "BUILD_DIR=${CMAKE_BINARY_DIR}"
      "${Python3_EXECUTABLE}" -m pytest -q "sim/test_sim.py::test_vendor"
    DEPENDS sim_vendor
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    VERBATIM)
endif()
