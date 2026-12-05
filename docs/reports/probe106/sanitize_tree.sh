#!/usr/bin/env bash
# Prompt 106b: the sanitizer's tree. HEAD's core/ (results/builder106b/head.tar) on the
# Linux file system, a pristine copy beside it for the plants' restore, the cuda test
# program built with CUDA on, -Werror (the project's CMake and flags) and -lineinfo
# (line tables only) into ~/build/s106b.
set -eu
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
T=$HOME/s106b
rm -rf "$T" && mkdir -p "$T/tree" "$T/pristine"
tar -xf "$R/results/builder106b/head.tar" -C "$T/tree" core
find "$T/tree/core" -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.txt' -o -name '*.cu' -o -name '*.cuh' \) -exec sed -i 's/\r$//' {} +
cp -r "$T/tree/core" "$T/pristine/core"
B=$HOME/build/s106b
rm -rf "$B"
cmake -S "$T/tree/core" -B "$B" -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_WERROR=ON \
  -DCMAKE_CUDA_FLAGS=-lineinfo \
  -DPython_EXECUTABLE="$HOME/.venvs/cfd_clean_room/bin/python" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc > "$R/results/builder106b/sanitize_tree.log" 2>&1
nice -n 10 cmake --build "$B" --target cfdcore_cuda_tests >> "$R/results/builder106b/sanitize_tree.log" 2>&1 && echo "build ok" || { echo "build failed"; grep -E "error" "$R/results/builder106b/sanitize_tree.log" | head -20; }
ls -la "$B/cfdcore_cuda_tests"
