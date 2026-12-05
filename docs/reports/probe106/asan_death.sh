#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
export CFD_REQUIRE_CUDA=1 ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0
cd $HOME/build/asan106
./cfdcore_cuda_tests --gtest_filter='CudaRunDeathTest.*' > /mnt/c/Users/tomat/Projects/cfd_clean_room/results/builder106/asan/death_noleaks.log 2>&1
echo "exit $?"
grep -E "^\[  (PASSED|FAILED)  \]|ERROR: AddressSanitizer" /mnt/c/Users/tomat/Projects/cfd_clean_room/results/builder106/asan/death_noleaks.log
