# Prompt 125's standalone 3D flow program (docs/reports/phase8_speed_probe.md).
# It is linked to nothing in core/.
#
#   cmake -S docs/reports/probe125 -B ~/build/probe125 -DCMAKE_BUILD_TYPE=Release \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc
#   cmake --build ~/build/probe125
#
# gate125:           the checks of section 0 (known flow, advection, pressure)
# room125:           the room: the mass check and every timing but the cubes'
# blocks125:         one grid against cubes (section 4f)
# *_fault1, 2, 3:    the same programs with one planted fault each (device125.cuh)

cmake_minimum_required(VERSION 3.26)
project(probe125 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)
# A multiply and an add may fuse (nvcc's default): nothing here is held to the
# Python reference bit for bit.
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG --extended-lambda -Xcompiler=-Wall,-Wextra")

foreach(program IN ITEMS gate125 room125 blocks125)
    add_executable(${program} ${program}.cu)
endforeach()
foreach(fault IN ITEMS 1 2 3)
    foreach(program IN ITEMS gate125 room125)
        add_executable(${program}_fault${fault} ${program}.cu)
        target_compile_definitions(${program}_fault${fault} PRIVATE PROBE125_FAULT=${fault})
    endforeach()
endforeach()
