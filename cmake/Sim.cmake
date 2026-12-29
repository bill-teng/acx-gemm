# Simulation targets. Staging, manifest generation, and build rules live here;
# a small inline Python invocation calls cocotb_tools.runner for every backend
# named by SIM.

if(SIM STREQUAL "verilator" AND NOT VERILATOR)
  message(FATAL_ERROR "SIM=verilator needs verilator; set VERILATOR or pick another SIM")
endif()

set(SIM_BUILD_ARGS "" CACHE STRING "Extra arguments for every simulator build (;-separated)")
set(SIM_EXTRA_SOURCES "" CACHE STRING "Extra HDL sources for every simulator build (;-separated)")
# The default holds stand-ins for the Achronix files that rtl/mac.v.in includes. Set it to
# <ACE>/libraries to simulate with Achronix's own.
set(SIM_INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/sim/acx" CACHE STRING
  "Include directories for every simulator build (;-separated)")
set(WAVES OFF CACHE BOOL "Record a waveform trace of each simulation")

cmake_path(GET Python3_EXECUTABLE PARENT_PATH _SIM_PYTHON_DIR)
string(JOIN "; " _SIM_BUILD_PY
  "import json, sys"
  "from pathlib import Path"
  "from cocotb_tools import config"
  "from cocotb_tools.runner import get_runner"
  "m = json.loads(Path(sys.argv[1]).read_text())"
  "b = Path(m['build_dir'])"
  "[(p.symlink_to(getattr(config, k)) if not p.is_symlink() else None, setattr(config, k, p)) for k in ('share_dir', 'libs_dir') for p in [b / k.removesuffix('_dir')] if ' ' in str(getattr(config, k))]"
  "get_runner(m['sim']).build(hdl_toplevel=m['top'], sources=m['sources'], includes=m['includes'], build_args=m['build_args'], build_dir=b, timescale=('1ns', '1ps') if m['sim'] in {'verilator', 'icarus', 'xcelium'} else None, waves=m['waves'])"
)

function(_sim_json_str out val)
  string(REPLACE "\\" "\\\\" val "${val}")
  string(REPLACE "\"" "\\\"" val "${val}")
  set(${out} "\"${val}\"" PARENT_SCOPE)
endfunction()

function(_sim_json_array out)
  set(arr "[]")
  set(idx 0)
  foreach(item IN LISTS ARGN)
    _sim_json_str(encoded "${item}")
    string(JSON arr SET "${arr}" ${idx} ${encoded})
    math(EXPR idx "${idx} + 1")
  endforeach()
  set(${out} "${arr}" PARENT_SCOPE)
endfunction()

# add_sim(NAME mac TOP mac MODULE check_mac RTL_DIR ${CMAKE_BINARY_DIR}/rtl
#   SOURCES a.v b.v [VERILATOR_ARGS ...] [INCLUDE_DIRS ...] [ENV K=V ...]
#   [TARGET_DEPENDS producer ...] [DEPENDS file ...] [TEST test_mac]
#   [TARGET sim_mac] [NO_TEST] [WAVES] [EXCLUDE_FROM_ALL])
#
# The build writes sim/<NAME>.json, and pytest reads it to run the simulation
# without recompiling. VERILATOR_ARGS apply only when SIM is verilator; use
# SIM_BUILD_ARGS for arguments that every backend accepts. TARGET_DEPENDS names
# the targets that generate SOURCES, which keeps parallel builds ordered.
function(add_sim)
  cmake_parse_arguments(PARSE_ARGV 0 S "NO_TEST;WAVES;EXCLUDE_FROM_ALL"
    "NAME;TOP;MODULE;RTL_DIR;TEST;TARGET"
    "SOURCES;VERILATOR_ARGS;INCLUDE_DIRS;ENV;DEPENDS;TARGET_DEPENDS")
  if(NOT S_TEST)
    set(S_TEST "test_${S_NAME}")
  endif()
  if(NOT S_TARGET)
    set(S_TARGET "sim_${S_NAME}")
  endif()

  set(build_args ${SIM_BUILD_ARGS})
  if(SIM STREQUAL "verilator")
    list(APPEND build_args ${S_VERILATOR_ARGS})
  endif()

  set(manifest_path "${CMAKE_BINARY_DIR}/sim/${S_NAME}.json")
  set(cfg_path "${CMAKE_BINARY_DIR}/sim/${S_NAME}.cfg.json")
  set(raw_build_dir "${CMAKE_BINARY_DIR}/sim/${S_NAME}")
  cmake_path(ABSOLUTE_PATH raw_build_dir NORMALIZE)
  set(rtl_dir "${S_RTL_DIR}")
  cmake_path(ABSOLUTE_PATH rtl_dir NORMALIZE)

  set(all_sources "")
  foreach(source IN LISTS S_SOURCES SIM_EXTRA_SOURCES)
    cmake_path(ABSOLUTE_PATH source NORMALIZE)
    list(APPEND all_sources "${source}")
  endforeach()

  set(all_includes "")
  foreach(directory IN LISTS S_INCLUDE_DIRS SIM_INCLUDE_DIRS)
    cmake_path(ABSOLUTE_PATH directory NORMALIZE)
    list(APPEND all_includes "${directory}")
  endforeach()

  set(headers "")
  foreach(directory IN LISTS all_includes)
    file(GLOB_RECURSE found CONFIGURE_DEPENDS
      "${directory}/*.v" "${directory}/*.vh" "${directory}/*.sv" "${directory}/*.svh")
    list(APPEND headers ${found})
  endforeach()

  # Verilator writes source paths into its generated makefile unquoted, so
  # stage into a space-free /tmp directory whenever any path contains a space.
  set(staged FALSE)
  foreach(path IN LISTS raw_build_dir all_sources all_includes)
    if(path MATCHES " ")
      set(staged TRUE)
      break()
    endif()
  endforeach()

  set(stage_cmds "")
  if(staged)
    string(MD5 key "${raw_build_dir}")
    set(build_dir "/tmp/vp815-sim-${key}")
    set(src_dir "${build_dir}/src")
    list(APPEND stage_cmds COMMAND "${CMAKE_COMMAND}" -E make_directory "${src_dir}")
    set(staged_sources "")
    foreach(source IN LISTS all_sources)
      cmake_path(GET source FILENAME src_name)
      set(target "${src_dir}/${src_name}")
      list(APPEND stage_cmds COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${source}" "${target}")
      list(APPEND staged_sources "${target}")
    endforeach()
    set(staged_includes "")
    foreach(directory IN LISTS all_includes)
      if(directory MATCHES " ")
        # A symlink is not enough, because Verilator writes the path that it resolves to.
        list(LENGTH staged_includes index)
        set(target "${build_dir}/include${index}")
        list(APPEND stage_cmds COMMAND "${CMAKE_COMMAND}" -E copy_directory "${directory}" "${target}")
        set(directory "${target}")
      endif()
      list(APPEND staged_includes "${directory}")
    endforeach()
  else()
    set(build_dir "${raw_build_dir}")
    list(APPEND stage_cmds COMMAND "${CMAKE_COMMAND}" -E make_directory "${build_dir}")
    set(staged_sources ${all_sources})
    set(staged_includes ${all_includes})
  endif()

  if(S_WAVES OR WAVES)
    set(waves_json "true")
  else()
    set(waves_json "false")
  endif()

  set(env_json "{}")
  foreach(item IN LISTS S_ENV)
    string(FIND "${item}" "=" eq_pos)
    if(eq_pos LESS 0)
      message(FATAL_ERROR "ENV entry '${item}' must have KEY=VALUE form")
    endif()
    string(SUBSTRING "${item}" 0 ${eq_pos} env_k)
    math(EXPR val_pos "${eq_pos} + 1")
    string(SUBSTRING "${item}" ${val_pos} -1 env_v)
    _sim_json_str(env_v_json "${env_v}")
    string(JSON env_json SET "${env_json}" "${env_k}" ${env_v_json})
  endforeach()

  _sim_json_str(name_json "${S_NAME}")
  _sim_json_str(sim_json "${SIM}")
  _sim_json_str(top_json "${S_TOP}")
  _sim_json_str(module_json "${S_MODULE}")
  _sim_json_str(build_dir_json "${build_dir}")
  _sim_json_str(rtl_dir_json "${rtl_dir}")
  _sim_json_str(results_json "${rtl_dir}/${S_TOP}.xml")
  _sim_json_array(sources_json ${staged_sources})
  _sim_json_array(build_args_json ${build_args})
  _sim_json_array(includes_json ${staged_includes})

  set(manifest "{}")
  string(JSON manifest SET "${manifest}" "name" ${name_json})
  string(JSON manifest SET "${manifest}" "sim" ${sim_json})
  string(JSON manifest SET "${manifest}" "top" ${top_json})
  string(JSON manifest SET "${manifest}" "module" ${module_json})
  string(JSON manifest SET "${manifest}" "build_dir" ${build_dir_json})
  string(JSON manifest SET "${manifest}" "rtl_dir" ${rtl_dir_json})
  string(JSON manifest SET "${manifest}" "results" ${results_json})
  string(JSON manifest SET "${manifest}" "sources" ${sources_json})
  string(JSON manifest SET "${manifest}" "build_args" ${build_args_json})
  string(JSON manifest SET "${manifest}" "includes" ${includes_json})
  string(JSON manifest SET "${manifest}" "waves" ${waves_json})
  string(JSON manifest SET "${manifest}" "env" ${env_json})
  file(GENERATE OUTPUT "${cfg_path}" CONTENT "${manifest}\n")

  # The stamp sits beside the simulator, so clearing /tmp triggers a rebuild.
  add_custom_command(
    OUTPUT "${manifest_path}" "${build_dir}/.stamp"
    ${stage_cmds}
    COMMAND "${CMAKE_COMMAND}" -E env --modify "PATH=path_list_prepend:${_SIM_PYTHON_DIR}"
      "${Python3_EXECUTABLE}" -c "${_SIM_BUILD_PY}" "${cfg_path}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${cfg_path}" "${manifest_path}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${build_dir}/.stamp"
    DEPENDS ${S_SOURCES} ${SIM_EXTRA_SOURCES} ${S_DEPENDS} ${headers}
      "${cfg_path}" "${CMAKE_SOURCE_DIR}/cmake/Sim.cmake"
    COMMENT "Building ${SIM} simulation (${S_NAME})"
    VERBATIM)
  add_custom_target(${S_TARGET} ALL DEPENDS "${manifest_path}")
  if(S_EXCLUDE_FROM_ALL)
    set_target_properties(${S_TARGET} PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()
  if(S_TARGET_DEPENDS)
    add_dependencies(${S_TARGET} ${S_TARGET_DEPENDS})
  endif()

  if(NOT S_NO_TEST)
    add_test(NAME "${S_NAME}"
      COMMAND "${CMAKE_COMMAND}" -E env "BUILD_DIR=${CMAKE_BINARY_DIR}"
        "${Python3_EXECUTABLE}" -m pytest -q "sim/test_sim.py::${S_TEST}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
  endif()
endfunction()
