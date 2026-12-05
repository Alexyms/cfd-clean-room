#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
# The poisoned copy: HEAD's archive on the Linux file system, poison106.py applied,
# CUDA on, -Werror, the test program and the Python module in ~/build/p106.
set -eu
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
T=$HOME/p106/tree
rm -rf $HOME/p106 && mkdir -p $T $HOME/p106/pristine
tar -xf $R/results/builder106/head.tar -C $T core
tar -xf $R/results/builder106/head.tar -C $HOME/p106/pristine core
find $T/core $HOME/p106/pristine/core -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.txt' -o -name '*.cu' -o -name '*.cuh' \) -exec sed -i 's/\r$//' {} +
~/.venvs/cfd_clean_room/bin/python $R/docs/reports/probe106/poison106.py $T
(cd $HOME/p106 && diff -ruN pristine/core tree/core > $R/results/builder106/poison.patch || true)
B=$HOME/build/p106
cmake -S $T/core -B $B -G Ninja -DCFD_CORE_CUDA=ON -DCFD_CORE_WERROR=ON \
  -DPython_EXECUTABLE=$HOME/.venvs/cfd_clean_room/bin/python \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc > /tmp/p106.log 2>&1
nice -n 10 cmake --build $B >> /tmp/p106.log 2>&1 && echo "poison build ok" || { echo "poison build failed"; grep -E "error" /tmp/p106.log | head -20; }
ls $B/_cfdcore*.so $B/cfdcore_cuda_tests
