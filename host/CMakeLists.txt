cmake_minimum_required(VERSION 3.25)
project(acx CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(acx STATIC acx.cpp gemm.cpp software.cpp)
target_compile_features(acx PUBLIC cxx_std_20)
target_compile_options(acx PRIVATE -Wall -Wextra)
target_include_directories(acx PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(acx PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(acx PUBLIC Threads::Threads)

option(ACX_PYTHON "Build the acx Python module" ${PROJECT_IS_TOP_LEVEL})
if(ACX_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(acx_python python.cpp)
  target_link_libraries(acx_python PRIVATE acx)
  set_target_properties(acx_python PROPERTIES OUTPUT_NAME acx)
endif()

option(ACX_TESTS "Build the GoogleTest tests" ${PROJECT_IS_TOP_LEVEL})
if(ACX_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    EXCLUDE_FROM_ALL)
  set(BUILD_GMOCK OFF)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(host_test ../tests/test_host.cpp)
  target_link_libraries(host_test PRIVATE acx GTest::gtest_main)
  add_test(NAME host COMMAND host_test)
endif()
