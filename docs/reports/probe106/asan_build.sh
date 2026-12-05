#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
# The cuda GoogleTests with AddressSanitizer on every host function (the C++ sources and
# the host side of the .cu files), in ~/build/asan106; no Python module, -Werror off.
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
B=$HOME/build/asan106
cmake -S $R/core -B $B -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_PYTHON=OFF -DCFD_CORE_WERROR=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
  -DCMAKE_CUDA_FLAGS="-Xcompiler=-fsanitize=address,-fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address" > /tmp/asan106.log 2>&1 && \
  nice -n 10 cmake --build $B --target cfdcore_cuda_tests >> /tmp/asan106.log 2>&1
echo "asan build exit $?"
tail -3 /tmp/asan106.log
