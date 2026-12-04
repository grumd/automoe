cmake_minimum_required(VERSION 3.28)
project(automoe VERSION 0.0.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

# One CUDA runtime per process: the gpu module links the shared cudart, so executables with .cu files must too.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit 13 REQUIRED)

option(AUTOMOE_BUILD_TESTS "Build tests" ON)

include(cmake/warnings.cmake)
include(cmake/module.cmake)

add_subdirectory(src)

if(AUTOMOE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

