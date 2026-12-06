#!/usr/bin/env bash
# Prompt 106b: the float sweep's tree. HEAD's archive (results/builder106b/head.tar,
# from `git archive HEAD` on Windows) on the Linux file system, make_sweep_patch.py
# applied, the patch written beside the probe, the CPU core's Python module built
# without CUDA under -Werror (the project's CMake and flags) into ~/build/f106b.
set -eu
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
T=$HOME/f106b
rm -rf "$T" && mkdir -p "$T/tree" "$T/pristine"
tar -xf "$R/results/builder106b/head.tar" -C "$T/tree"
tar -xf "$R/results/builder106b/head.tar" -C "$T/pristine" core
# git archive writes CRLF on this checkout: the edit works on LF text.
find "$T/tree/core" "$T/pristine/core" -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.txt' -o -name '*.cu' -o -name '*.cuh' \) -exec sed -i 's/\r$//' {} +
find "$T/tree/scripts" "$T/tree/src" -type f -name '*.py' -exec sed -i 's/\r$//' {} +
~/.venvs/cfd_clean_room/bin/python "$R/docs/reports/probe106/make_sweep_patch.py" "$T/tree"
(cd "$T" && diff -ru pristine/core tree/core > float_sweep.patch || true)
sed -e 's#^--- pristine/#--- a/#' -e 's#^+++ tree/#+++ b/#' "$T/float_sweep.patch" > "$R/docs/reports/probe106/float_sweep.patch"
B=$HOME/build/f106b
rm -rf "$B"
cmake -S "$T/tree/core" -B "$B" -G Ninja -DCFD_CORE_CUDA=OFF -DCFD_CORE_WERROR=ON \
  -DPython_EXECUTABLE="$HOME/.venvs/cfd_clean_room/bin/python" > "$R/results/builder106b/sweep_tree.log" 2>&1
cmake --build "$B" >> "$R/results/builder106b/sweep_tree.log" 2>&1 && echo "build ok" || { echo "build failed"; grep -E "error" "$R/results/builder106b/sweep_tree.log" | head -30; }
ls "$B"/*.so
