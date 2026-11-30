# Prompt 100's programs (docs/reports/phase6_device_run.md).
#
# The device probe, against the checkout's core with CFD_CORE_CUDA ON, so that it
# takes the core's flags, and prompt 98's transcription of the face value
# (docs/reports/probe98/kernels98.cu) linked unchanged, built as prompt 98 built
# it under the core's CUDA flags:
#
#   cmake -S docs/reports/probe100 -B ~/build/probe100 -G Ninja \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc
#   cmake --build ~/build/probe100
#
# The CPU timer alone, against another tree of the core (main's, say), without
# CUDA:
#
#   cmake -S docs/reports/probe100 -B ~/build/cpu100-base -G Ninja \
#       -DCPU100_ONLY=ON -DCPU100_CORE=/path/to/core

cmake_minimum_required(VERSION 3.26)
option(CPU100_ONLY "Build the CPU timer alone, without CUDA" OFF)
set(CPU100_CORE "${CMAKE_CURRENT_SOURCE_DIR}/../../../core" CACHE PATH "The core's tree")

# The core enables CUDA itself, with its host compiler and architecture, as
# prompt 98's probe let it; this project's CUDA follows it.
project(probe100 LANGUAGES CXX)
if(CPU100_ONLY)
    set(CFD_CORE_CUDA OFF CACHE BOOL "" FORCE)
else()
    set(CFD_CORE_CUDA ON CACHE BOOL "" FORCE)
endif()
set(CFD_CORE_TESTS OFF CACHE BOOL "" FORCE)
set(CFD_CORE_PYTHON OFF CACHE BOOL "" FORCE)
add_subdirectory(${CPU100_CORE} core)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG")

add_executable(cpu100 cpu100.cpp)
target_link_libraries(cpu100 PRIVATE cfdcore cfdcore_flags)

if(NOT CPU100_ONLY)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES 89)
    set(CMAKE_CUDA_FLAGS_RELEASE "-DNDEBUG")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(PROBE98 ${CMAKE_CURRENT_SOURCE_DIR}/../probe98)
    add_library(kernels98 STATIC ${PROBE98}/kernels98.cu)
    target_include_directories(kernels98 PUBLIC ${PROBE98})
    target_compile_definitions(kernels98 PRIVATE PROBE98_BUILD="fmad_false")
    target_link_libraries(kernels98 PRIVATE cfdcore_cuda_flags PUBLIC CUDA::cudart)

    add_executable(probe100 probe100.cu)
    target_link_libraries(probe100 PRIVATE cfdcore_cuda cfdcore cfdcore_cuda_flags kernels98)
endif()
