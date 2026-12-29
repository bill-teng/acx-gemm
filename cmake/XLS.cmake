include(cmake/CPM.cmake)
include(cmake/xls-lock.cmake)

if(APPLE AND CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64")
  set(platform arm64)
elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  set(platform ubuntu2004)
else()
  message(FATAL_ERROR "Unsupported host platform for XLS binaries")
endif()

set(XLS_BIN "${CMAKE_BINARY_DIR}/xls")
foreach(tool ir_converter_main opt_main codegen_main dslx_interpreter_main)
  set(asset "${tool}-${platform}")
  CPMAddPackage(NAME ${tool} VERSION 0.67.0 DOWNLOAD_ONLY YES
    URL "https://github.com/xlsynth/xlsynth/releases/download/v0.67.0/${asset}"
    URL_HASH "SHA256=${${asset}_sha}" DOWNLOAD_NO_EXTRACT TRUE)
  file(MAKE_DIRECTORY "${XLS_BIN}")
  file(COPY_FILE "${${tool}_SOURCE_DIR}/${asset}" "${XLS_BIN}/${tool}" ONLY_IF_DIFFERENT)
  file(CHMOD "${XLS_BIN}/${tool}" PERMISSIONS OWNER_READ OWNER_EXECUTE OWNER_WRITE)
endforeach()

function(xls_compile)
  cmake_parse_arguments(PARSE_ARGV 0 XLS "NO_END_REGISTERS" "SOURCE;OUTPUT;TOP;MODULE;PIPELINE_STAGES" "")
  if(NOT XLS_SOURCE OR NOT XLS_OUTPUT)
    message(FATAL_ERROR "xls_compile requires SOURCE and OUTPUT")
  endif()
  get_filename_component(src_abs "${XLS_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
  get_filename_component(stem "${src_abs}" NAME_WE)
  # A source can import the other modules in its folder, and those in dslx/math.
  get_filename_component(src_dir "${src_abs}" DIRECTORY)
  set(math_dir "${CMAKE_SOURCE_DIR}/dslx/math")
  file(GLOB modules CONFIGURE_DEPENDS "${src_dir}/*.x" "${math_dir}/*.x")
  if(NOT XLS_MODULE)
    set(XLS_MODULE "${stem}")
  endif()
  if(NOT XLS_TOP)
    set(XLS_TOP "${XLS_MODULE}")
  endif()

  get_filename_component(out_dir "${XLS_OUTPUT}" DIRECTORY)
  get_filename_component(out_stem "${XLS_OUTPUT}" NAME_WE)
  set(ir "${out_dir}/${out_stem}.ir")
  set(opt "${out_dir}/${out_stem}.opt.ir")
  set(tmp "${out_dir}/${out_stem}.tmp")

  set(codegen_deps "${opt}" "${XLS_BIN}/codegen_main")
  if(DEFINED XLS_PIPELINE_STAGES)
    set(stages_stamp "${out_dir}/${out_stem}.stages")
    file(GENERATE OUTPUT "${stages_stamp}" CONTENT "${XLS_PIPELINE_STAGES}\n")
    list(APPEND codegen_deps "${stages_stamp}")
    set(codegen_args
      --generator=pipeline
      --pipeline_stages=${XLS_PIPELINE_STAGES}
      --delay_model=asap7
      --input_valid_signal=in_valid
      --output_valid_signal=out_valid
      --reset=rst
      --reset_data_path=false)
    if(XLS_NO_END_REGISTERS)
      list(APPEND codegen_args --flop_inputs=false --flop_outputs=false)
    endif()
  else()
    set(codegen_args --generator=combinational)
  endif()

  add_custom_command(
    OUTPUT "${ir}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
    COMMAND "${XLS_BIN}/ir_converter_main" "--dslx_path=${src_dir}:${math_dir}" "--top=${XLS_TOP}" "--output_file=${ir}" "${src_abs}"
    DEPENDS ${modules} "${XLS_BIN}/ir_converter_main"
    COMMENT "DSLX -> IR (${XLS_TOP} -> ${out_stem}.ir)"
    VERBATIM)

  add_custom_command(
    OUTPUT "${opt}"
    COMMAND "${XLS_BIN}/opt_main" "--output_path=${opt}" "${ir}"
    DEPENDS "${ir}" "${XLS_BIN}/opt_main"
    COMMENT "Optimizing XLS IR (${out_stem}.opt.ir)"
    VERBATIM)

  add_custom_command(
    OUTPUT "${XLS_OUTPUT}"
    COMMAND "${XLS_BIN}/codegen_main" ${codegen_args} --use_system_verilog=true "--module_name=${XLS_MODULE}" "--output_verilog_path=${tmp}" "${opt}"
    COMMAND "${CMAKE_COMMAND}" -E rename "${tmp}" "${XLS_OUTPUT}"
    DEPENDS ${codegen_deps}
    COMMENT "Generating SystemVerilog (${XLS_OUTPUT})"
    VERBATIM)
endfunction()
