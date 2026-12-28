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

function(configure_gemm)
  cmake_parse_arguments(PARSE_ARGV 0 G "CLOCKED;TC" "OUTPUT" "")
  set(GEMM_MLP_CLK_PORT "")
  set(GEMM_WEIGHT_PORT "")
  set(GEMM_RESULT_VALID "")
  set(GEMM_OUT_EXTRA "")
  if(G_CLOCKED)
    set(GEMM_MLP_CLK_PORT "    input wire mlp_clk,\n")
    set(GEMM_LANE_INST
"  wire valid, launch;
  reg req_toggle;
  always @(posedge clk) begin
    if (rst) req_toggle <= 1'b0;
    else if (launch) req_toggle <= ~req_toggle;
  end
  reg req_mlp_d1, req_mlp_d2;
  always @(posedge mlp_clk) begin
    if (rst) begin
      req_mlp_d1 <= 1'b0;
      req_mlp_d2 <= 1'b0;
    end else begin
      req_mlp_d1 <= req_toggle;
      req_mlp_d2 <= req_mlp_d1;
    end
  end
  wire lane_in_valid = req_mlp_d1 ^ req_mlp_d2;
  wire lane_out_valid;
  wire [23:0] lane_out;
  lane arithmetic(.clk(mlp_clk), .rst(rst), .in_valid(lane_in_valid), .out_valid(lane_out_valid),
    .a(state[4095:3840]), .b(state[3839:3584]), .sa(state[3583:3576]), .sb(state[3575:3568]),
    .acc(state[3567:3544]), .out(lane_out));
  reg resp_toggle;
  reg [23:0] resp_data;
  always @(posedge mlp_clk) begin
    if (rst) begin
      resp_toggle <= 1'b0;
      resp_data <= 24'b0;
    end else if (lane_out_valid) begin
      resp_toggle <= ~resp_toggle;
      resp_data <= lane_out;
    end
  end
  reg resp_clk_d1, resp_clk_d2;
  reg [23:0] resp_data_clk;
  always @(posedge clk) begin
    if (rst) begin
      resp_clk_d1 <= 1'b0;
      resp_clk_d2 <= 1'b0;
      resp_data_clk <= 24'b0;
    end else begin
      resp_clk_d1 <= resp_toggle;
      resp_clk_d2 <= resp_clk_d1;
      resp_data_clk <= resp_data;
    end
  end
  assign valid = resp_clk_d1 ^ resp_clk_d2;
  assign result = resp_data_clk;")
    set(GEMM_RESULT_VALID ".result_valid(valid),")
    set(GEMM_OUT_EXTRA ", launch")
  else()
    set(GEMM_LANE_INST
"  lane arithmetic(.a(state[4095:3840]), .b(state[3839:3584]),
    .sa(state[3583:3576]), .sb(state[3575:3568]), .acc(state[3567:3544]), .out(result));")
  endif()
  if(G_TC)
    set(GEMM_WEIGHT_PORT "    output wire weight,\n")
    string(APPEND GEMM_OUT_EXTRA ", weight")
  endif()
  configure_file(rtl/gemm.v.in "${G_OUTPUT}" @ONLY)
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
configure_gemm(OUTPUT "${rtl}/gemm.sv")
add_custom_target(gemm ALL DEPENDS "${rtl}/gemm.sv" lane engine)
add_sim(NAME gemm TOP gemm MODULE check_gemm RTL_DIR "${rtl}"
  SOURCES "${rtl}/gemm.sv" "${rtl}/engine.sv" "${rtl}/lane.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS gemm)
add_test(NAME reference COMMAND "${Python3_EXECUTABLE}" -m pytest -q tests
  -o "pythonpath='${CMAKE_BINARY_DIR}/host'" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
add_test(NAME controller COMMAND "${XLS_BIN}/dslx_interpreter_main" "${CMAKE_SOURCE_DIR}/dslx/core/engine.x")

set(LANE_STAGES 4 CACHE STRING "Clocked XLS arithmetic stages for synthesis")
if(NOT LANE_STAGES MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "LANE_STAGES must be positive")
endif()
set(VENDOR_LANE "" CACHE FILEPATH "Optional self-contained clocked vendor lane Verilog")
set(clocked "${CMAKE_BINARY_DIR}/clocked")
xls_compile(SOURCE dslx/core/engine.x OUTPUT "${clocked}/engine.sv" TOP scheduled)
xls_compile(SOURCE dslx/math/lane.x OUTPUT "${clocked}/lane.sv" PIPELINE_STAGES ${LANE_STAGES})
configure_gemm(OUTPUT "${clocked}/gemm.sv" CLOCKED)
add_custom_target(pipeline DEPENDS "${clocked}/engine.sv" "${clocked}/lane.sv" "${clocked}/gemm.sv")
add_sim(NAME clocked TOP gemm MODULE check_gemm RTL_DIR "${clocked}"
  SOURCES "${clocked}/gemm.sv" "${clocked}/engine.sv" "${clocked}/lane.sv" VERILATOR_ARGS -Wno-fatal
  TARGET_DEPENDS pipeline)
if(VENDOR_LANE)
  if(NOT EXISTS "${VENDOR_LANE}")
    message(FATAL_ERROR "Missing vendor lane file")
  endif()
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
