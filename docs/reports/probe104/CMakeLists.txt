# Prompt 104's device program (docs/reports/phase6_device_elementary.md,
# section 1), built against the core with CFD_CORE_CUDA ON so that it takes the
# core's flags:
#
#   cmake -S docs/reports/probe104 -B ~/build/probe104 -G Ninja \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc
#   cmake --build ~/build/probe104
#
# elementary104: the device form of log, exp and pow against the C library on
#                prompt 98's captured arguments and on random ones
# division104:   one division under the core's CUDA flags, whose SASS the probe
#                reads (an object library, never launched)

cmake_minimum_required(VERSION 3.26)
project(probe104 LANGUAGES CXX)

set(CFD_CORE_CUDA ON CACHE BOOL "" FORCE)
set(CFD_CORE_TESTS OFF CACHE BOOL "" FORCE)
set(CFD_CORE_PYTHON OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core core)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(elementary104 elementary104.cpp)
target_link_libraries(elementary104 PRIVATE cfdcore_cuda cfdcore cfdcore_flags)

enable_language(CUDA)
set(CMAKE_CUDA_ARCHITECTURES 89)
add_library(division104 OBJECT division104.cu)
target_link_libraries(division104 PRIVATE cfdcore_cuda_flags)
