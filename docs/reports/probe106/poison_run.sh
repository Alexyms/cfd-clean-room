#!/usr/bin/env bash
# Round 0's script as it ran from results/builder106/, committed in round 1 (review S6).
# A script or source it names under results/builder106/ is the copy beside this file.
# The poisoned build's CTest cuda label and the device's parity modules under each byte.
R=/mnt/c/Users/tomat/Projects/cfd_clean_room
B=$HOME/build/p106
O=$R/results/builder106/poison
mkdir -p $O
export CFD_REQUIRE_CUDA=1 CFD_CORE_REQUIRED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4
for P in ${BYTES:-unset 0xff 0x41}; do
  if [ $P = unset ]; then unset CFD_PROBE106_POISON; else export CFD_PROBE106_POISON=$P; fi
  echo "== $P ctest start $(date -Is)"
  (cd $B && ctest -L cuda --output-junit $O/ctest_$P.xml > $O/ctest_$P.log 2>&1); echo "ctest exit $?"
  grep -E "tests passed|tests failed" $O/ctest_$P.log
  if [ $P != unset ]; then
    echo "== $P parity start $(date -Is)"
    (cd $R && PYTHONPATH=$B:$R ~/.venvs/cfd_clean_room/bin/python -m pytest -q -p no:cacheprovider --tb=line \
       --junitxml=$O/parity_$P.xml tests/test_core_cuda_momentum.py tests/test_core_cuda_transport.py \
       tests/test_core_cuda_march.py tests/test_core_cuda_pressure.py tests/test_core_cuda_turbulence.py \
       tests/test_core_cuda_flow.py > $O/parity_$P.log 2>&1); echo "parity exit $?"
    tail -2 $O/parity_$P.log
  fi
done
echo "poison done $(date -Is)"
