#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
# The ASan build's cuda GoogleTests, whole, no compute-sanitizer. CUDA maps device memory
# where ASan keeps its shadow gap, so the gap is left unprotected.
export CFD_REQUIRE_CUDA=1 ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1
cd $HOME/build/asan106
echo "start $(date -Is)"
./cfdcore_cuda_tests > /mnt/c/Users/tomat/Projects/cfd_clean_room/results/builder106/asan/gtest.log 2>&1
echo "exit $? end $(date -Is)"
grep -E "^\[  (PASSED|FAILED)  \]|ERROR: (Address|Leak)Sanitizer" /mnt/c/Users/tomat/Projects/cfd_clean_room/results/builder106/asan/gtest.log | head
