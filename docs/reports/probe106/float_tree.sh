#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
# The float flux's tree: HEAD's archive on the Linux file system, the edit applied,
# the patch written, the CPU core's Python module built (no CUDA, -Werror) in ~/build/f106.
set -eu
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
T=$HOME/f106
rm -rf $T && mkdir -p $T/tree $T/pristine
tar -xf $R/results/builder106/head.tar -C $T/tree
tar -xf $R/results/builder106/head.tar -C $T/pristine core
# git archive writes CRLF on this checkout: the edit works on LF text.
find $T/tree/core $T/pristine/core -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.txt' -o -name '*.cu' -o -name '*.cuh' \) -exec sed -i 's/\r$//' {} +
~/.venvs/cfd_clean_room/bin/python $R/results/builder106/make_patch.py $T/tree
(cd $T && diff -ru pristine/core tree/core > float_flux.patch || true)
sed -e 's#^--- pristine/#--- a/#' -e 's#^+++ tree/#+++ b/#' $T/float_flux.patch > $R/results/builder106/float_flux.patch
B=$HOME/build/f106
cmake -S $T/tree/core -B $B -G Ninja -DCFD_CORE_CUDA=OFF -DCFD_CORE_WERROR=ON \
  -DPython_EXECUTABLE=$HOME/.venvs/cfd_clean_room/bin/python > /tmp/f106.log 2>&1
cmake --build $B >> /tmp/f106.log 2>&1 && echo "build ok" || { echo "build failed"; grep -E "error" /tmp/f106.log | head -30; }
ls $B/*.so
