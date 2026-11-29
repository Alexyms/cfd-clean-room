# Prompt 98's device programs (docs/reports/phase6_cuda_design.md, items 2 and 3),
# built against the core with CFD_CORE_CUDA ON so that they take its flags:
#
#   cmake -S docs/reports/probe98 -B ~/build/probe98 -G Ninja \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc
#   cmake --build ~/build/probe98
#
# device98:         the device measured (item 2)
# parity98:         parity on the device under the core's CUDA flags (--fmad=false)
# parity98_fused:   the same, its device side built with nvcc's default --fmad=true
#
# probe98.py's `build` runs these and records the two device objects' compile
# commands, so that the record shows the two builds differ by --fmad alone.

cmake_minimum_required(VERSION 3.26)
project(probe98 LANGUAGES CXX)

set(CFD_CORE_CUDA ON CACHE BOOL "" FORCE)
set(CFD_CORE_TESTS OFF CACHE BOOL "" FORCE)
set(CFD_CORE_PYTHON OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../core core)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)
set(CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-DNDEBUG")
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_executable(device98 device98.cu)
target_link_libraries(device98 PRIVATE cfdcore_cuda_flags CUDA::cudart)

# The device side under the core's CUDA flags.
add_library(kernels98 STATIC kernels98.cu)
target_compile_definitions(kernels98 PRIVATE PROBE98_BUILD="fmad_false")
target_link_libraries(kernels98 PRIVATE cfdcore_cuda_flags PUBLIC CUDA::cudart)

# The same with contraction allowed: the core's CUDA flags with --fmad=false
# replaced by nvcc's default, --fmad=true, and nothing else changed.
get_target_property(cuda_flags cfdcore_cuda_flags INTERFACE_COMPILE_OPTIONS)
string(REPLACE "--fmad=false" "--fmad=true" fused_flags "${cuda_flags}")
if(fused_flags STREQUAL cuda_flags)
    message(FATAL_ERROR "probe98: the core's CUDA flags carry no --fmad=false to replace")
endif()
add_library(kernels98_fused STATIC kernels98.cu)
target_compile_definitions(kernels98_fused PRIVATE PROBE98_BUILD="fmad_true")
target_compile_options(kernels98_fused PRIVATE ${fused_flags})
target_link_libraries(kernels98_fused PUBLIC CUDA::cudart)

foreach(variant IN ITEMS parity98 parity98_fused)
    add_executable(${variant} parity98.cpp)
    target_link_libraries(${variant} PRIVATE cfdcore cfdcore_flags)
endforeach()
target_link_libraries(parity98 PRIVATE kernels98)
target_link_libraries(parity98_fused PRIVATE kernels98_fused)
