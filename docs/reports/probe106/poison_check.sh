#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
B=$HOME/build/p106
cd $HOME/p106
g++ -std=c++20 -O1 -I$HOME/p106/tree/core/include -I$HOME/p106/tree/core/cuda/include -I/usr/local/cuda-13.3/include \
  $R/results/builder106/poison_check.cpp $B/libcfdcore_cuda.a $B/libcfdcore.a -L/usr/local/cuda-13.3/lib64 -lcudart -o poison_check || exit 1
echo "unset: $(./poison_check)"
echo "0xff: $(CFD_PROBE106_POISON=0xff ./poison_check)"
echo "0x41: $(CFD_PROBE106_POISON=0x41 ./poison_check)"
