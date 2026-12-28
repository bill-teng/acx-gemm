cmake_minimum_required(VERSION 3.25)
project(acx_checks NONE)
enable_testing()

get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(python "${root}/.venv/bin/python")

add_test(NAME lint COMMAND "${python}" -m ruff check --no-cache --no-fix .
  WORKING_DIRECTORY "${root}")
add_test(NAME format COMMAND "${python}" -m ruff format --no-cache --check .
  WORKING_DIRECTORY "${root}")
add_test(NAME pytest COMMAND "${python}" -B -m pytest -p no:cacheprovider -q tests
  WORKING_DIRECTORY "${root}")

add_custom_target(check
  COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure --no-tests=error --test-output-size-failed 3000
  VERBATIM)
