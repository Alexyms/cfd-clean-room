# The compiled core (ADR-017 A): the library cfdcore, its GoogleTest tests and
# the nanobind module _cfdcore.
#
#   cmake -S core -B ~/build/cfd-core -G Ninja
#   cmake --build ~/build/cfd-core
#   ctest --test-dir ~/build/cfd-core --output-on-failure
#
# Python reaches the module through `pip install --no-build-isolation ./core`,
# which scikit-build-core runs through this file with CFD_CORE_TESTS OFF
# (core/pyproject.toml). Builds go out of source, never into the checkout.
#
# CFD_CORE_CUDA (OFF by default; Phase 6 step 7, prompt 98) adds the CUDA
# module of core/cuda/ and its test, labelled `cuda`, which skips where no
# device is found. CI builds without it (ADR-017 A and D):
#
#   cmake -S core -B ~/build/cfd-core-cuda -G Ninja -DCFD_CORE_CUDA=ON \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc

cmake_minimum_required(VERSION 3.26)
project(cfdcore VERSION 0.1.0 LANGUAGES CXX)

option(CFD_CORE_TESTS "Build the GoogleTest tests" ON)
option(CFD_CORE_PYTHON "Build the nanobind module _cfdcore" ON)
option(CFD_CORE_CUDA "Build the CUDA kernels (Phase 6 step 7)" OFF)
option(CFD_CORE_WERROR "Treat the project's warnings as errors" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build out of source: cmake -S core -B ~/build/cfd-core")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# The optimisation level is CLAUDE.md's -O2, not CMake's Release default of -O3.
set(CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG")

# The project's flags (CLAUDE.md, C++ Coding Standards). -ffp-contract=off keeps
# a multiply and an add two roundings, as the reference rounds them (ADR-017 A).
# -march=x86-64-v3 (2026-11-20, ADR-017 A) is AVX2 by a name every compiler reads
# the same, so the build runs on any x86-64 processor from about 2015 on, where
# -march=native would tie it to the processor it was built on. A processor
# without AVX2 cannot run the module.
set(cfdcore_host_flags -Wall -Wextra -Wpedantic -O2 -ffp-contract=off -march=x86-64-v3)
add_library(cfdcore_flags INTERFACE)
target_compile_options(cfdcore_flags INTERFACE ${cfdcore_host_flags})
if(CFD_CORE_WERROR)
    target_compile_options(cfdcore_flags INTERFACE -Werror)
endif()

# The CUDA language (ADR-017 A, the CUDA step): the device of record is the RTX
# 4070 Laptop GPU, compute capability 8.9, and the toolkit 13.3 for WSL-Ubuntu.
# nvcc compiles the host side of a .cu file with the C++ compiler above, so that
# both sides of the core are built by one GCC; 13.3 accepts GCC up to 15 (its
# crt/host_config.h refuses a later one), and C++20 needs CUDA 12 or later.
if(CFD_CORE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
        message(FATAL_ERROR "CFD_CORE_CUDA: CUDA ${CMAKE_CUDA_COMPILER_VERSION} has no C++20; 12 or later")
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
        message(FATAL_ERROR "CFD_CORE_CUDA: GCC ${CMAKE_CXX_COMPILER_VERSION} is above the toolkit's supported range (up to 15)")
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    set(CMAKE_CUDA_FLAGS_RELEASE "-DNDEBUG")

    # The flags that decide parity, each the device's counterpart of a host flag:
    # --fmad=false: no multiply and add contracted into one rounding, as
    #   -ffp-contract=off on the host; nvcc's default is to contract.
    # --prec-div=true, --prec-sqrt=true: IEEE round-to-nearest division and square
    #   root in single precision (double precision is IEEE always); nvcc's
    #   default, written so that no later flag silently changes it.
    # --ftz=false: single-precision subnormals kept (double precision keeps them
    #   always); nvcc's default, written for the same reason.
    # No --use_fast_math, which implies the opposite of all four.
    # The host side of a .cu file takes the project's host flags but -Wpedantic:
    # nvcc's generated host source carries GCC-style line markers, which
    # -Wpedantic reports as an extension. The module's .cpp files keep it.
    set(cuda_flags -O2 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false
        "SHELL:-Xcompiler -Wall,-Wextra,-O2,-ffp-contract=off,-march=x86-64-v3")
    add_library(cfdcore_cuda_flags INTERFACE)
    target_compile_options(cfdcore_cuda_flags INTERFACE
        "$<$<COMPILE_LANGUAGE:CUDA>:${cuda_flags}>")
    if(CFD_CORE_WERROR)
        target_compile_options(cfdcore_cuda_flags INTERFACE
            $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>)
    endif()

    # The host flags for the C++ files of a target that also holds CUDA files
    # (prompt 100): the same flags as cfdcore_flags, applied to C++ alone, so
    # that nvcc is not handed them.
    add_library(cfdcore_cxx_flags INTERFACE)
    target_compile_options(cfdcore_cxx_flags INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:${cfdcore_host_flags}>")
    if(CFD_CORE_WERROR)
        target_compile_options(cfdcore_cxx_flags INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
    endif()

    # The device module: the toolchain's query and arithmetic (prompt 98), the
    # run object, the reduction plans, the planted solve and the shared face
    # value (prompt 100), the sum batches and the class step (prompt 101), the
    # march (prompt 102), the pressure correction (prompt 103), the elementary
    # functions and the momentum predictor (prompt 104), the turbulence model,
    # the wall functions and the flow solve's outer iteration (prompt 105).
    # planted.cpp is the planted solve's CPU side, built by the host compiler
    # under the core's flags.
    add_library(cfdcore_cuda STATIC
        cuda/src/device.cu
        cuda/src/elementary.cu
        cuda/src/faces.cu
        cuda/src/flow.cu
        cuda/src/march.cu
        cuda/src/momentum.cu
        cuda/src/planted.cpp
        cuda/src/planted.cu
        cuda/src/pressure.cu
        cuda/src/reductions.cu
        cuda/src/run.cu
        cuda/src/sums.cu
        cuda/src/transport.cu
        cuda/src/turbulence.cu)
    target_include_directories(cfdcore_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cuda/include>)
    target_link_libraries(cfdcore_cuda PRIVATE cfdcore_cuda_flags cfdcore_cxx_flags
        PUBLIC cfdcore CUDA::cudart)
endif()

add_library(cfdcore STATIC
    src/arrival.cpp
    src/channels.cpp
    src/dense.cpp
    src/elementary.cpp
    src/flow.cpp
    src/grid.cpp
    src/layout.cpp
    src/march.cpp
    src/momentum.cpp
    src/multigrid.cpp
    src/pressure.cpp
    src/recovery.cpp
    src/reduce.cpp
    src/scalar.cpp
    src/stopping.cpp
    src/transport.cpp
    src/turbulence.cpp
    src/walls.cpp)
target_include_directories(cfdcore PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(cfdcore PRIVATE cfdcore_flags)

if(CFD_CORE_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
        URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)
    add_executable(cfdcore_tests
        tests/test_dense.cpp
        tests/test_elementary.cpp
        tests/test_flow.cpp
        tests/test_grid.cpp
        tests/test_lanes.cpp
        tests/test_march.cpp
        tests/test_momentum.cpp
        tests/test_multigrid.cpp
        tests/test_positions.cpp
        tests/test_pressure.cpp
        tests/test_reduce.cpp
        tests/test_scalar.cpp
        tests/test_stopping.cpp
        tests/test_transport.cpp
        tests/test_turbulence.cpp
        tests/test_walls.cpp)
    target_link_libraries(cfdcore_tests PRIVATE cfdcore cfdcore_flags GTest::gtest_main)
    gtest_discover_tests(cfdcore_tests)
    # The modules at three directions, which no library build instantiates: the
    # program compiles their sources itself (review 92 S4).
    add_executable(cfdcore_three_directions_tests tests/test_three_directions.cpp)
    target_link_libraries(
        cfdcore_three_directions_tests PRIVATE cfdcore cfdcore_flags GTest::gtest_main)
    # GCC warns of an included file's anonymous namespace as it would of a header's.
    target_compile_options(cfdcore_three_directions_tests PRIVATE -Wno-subobject-linkage)
    gtest_discover_tests(cfdcore_three_directions_tests)

    # The CUDA module's test: built by the host compiler against cfdcore_cuda,
    # labelled `cuda` (ctest -L cuda), each test skipping with its reason where no
    # device is found (ADR-017 D).
    # test_kernels.cu holds the kernels the tests launch themselves (an index
    # map, a fault), built under the core's CUDA flags.
    if(CFD_CORE_CUDA)
        add_executable(cfdcore_cuda_tests
            cuda/tests/test_device.cpp
            cuda/tests/test_elementary.cpp
            cuda/tests/test_faces.cpp
            cuda/tests/test_flow.cpp
            cuda/tests/test_kernels.cu
            cuda/tests/test_march.cpp
            cuda/tests/test_momentum.cpp
            cuda/tests/test_planted.cpp
            cuda/tests/test_pressure.cpp
            cuda/tests/test_reductions.cpp
            cuda/tests/test_run.cpp
            cuda/tests/test_transport.cpp
            cuda/tests/test_turbulence.cpp)
        target_link_libraries(cfdcore_cuda_tests PRIVATE cfdcore_cuda cfdcore_cuda_flags
            cfdcore_cxx_flags GTest::gtest_main ${CMAKE_DL_LIBS})
        # The elementary test counts the fused instructions of the device form
        # in its own SASS and of the C library's variants (prompt 105).
        find_program(CFDCORE_CUOBJDUMP cuobjdump HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
        find_program(CFDCORE_OBJDUMP objdump REQUIRED)
        target_compile_definitions(cfdcore_cuda_tests PRIVATE
            CFDCORE_CUOBJDUMP="${CFDCORE_CUOBJDUMP}" CFDCORE_OBJDUMP="${CFDCORE_OBJDUMP}")
        gtest_discover_tests(cfdcore_cuda_tests PROPERTIES LABELS cuda)
    endif()
endif()

if(CFD_CORE_PYTHON)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        COMMAND_ERROR_IS_FATAL ANY)
    find_package(nanobind 3.1 CONFIG REQUIRED)
    # NOMINSIZE: the module is built at the project's -O2, not nanobind's -Os.
    nanobind_add_module(_cfdcore NOMINSIZE python/bindings.cpp)
    target_link_libraries(_cfdcore PRIVATE cfdcore cfdcore_flags)
    # With CUDA the module links the device module and answers cuda_device()
    # from it, for solver.backend: cuda (ADR-018 J); without it the same call
    # says it was built without.
    if(CFD_CORE_CUDA)
        target_link_libraries(_cfdcore PRIVATE cfdcore_cuda)
        target_compile_definitions(_cfdcore PRIVATE CFDCORE_CUDA=1)
    endif()
    install(TARGETS _cfdcore LIBRARY DESTINATION .)
endif()
